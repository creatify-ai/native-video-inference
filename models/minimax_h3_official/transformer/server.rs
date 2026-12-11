//! One public checkpoint owner, with replaceable request layouts.
use crate::{native::{PreparedRequest, ResidentModel, Runtime}, profile, Result};
use serde_json::{json, Value};
use std::{env, fs, io::{BufRead, BufReader, Read, Write}, os::unix::net::UnixListener,
    path::{Path, PathBuf}, rc::Rc, time::Instant};

#[derive(Default)]
struct Server {
    model:Option<Rc<ResidentModel>>, runtime:Option<Runtime>, paths:Option<Vec<String>>,
    identity:String, requests:usize, layouts:usize, initial_load:f64, poisoned:bool,
    /// Other models' native backends (NATIVE_BACKENDS_MANIFEST), run inside this owner process.
    #[cfg(feature="external-backends")]
    backends:Option<native_core_infra::native_backend::Registry>,
    /// H3's own switchable DiT checkpoints (H3_SWITCH_SELECTIONS), served from the pinned host cache.
    #[cfg(feature="external-backends")]
    selections:Option<std::collections::BTreeMap<String,crate::weight_residency::Selection>>,
    #[cfg(feature="external-backends")]
    weight_generation:u64,
    /// The dense library and request pool of an evicted model: the next load reuses its plans.
    #[cfg(feature="external-backends")]
    parked:Option<crate::native::WarmLoadCache>,
}
impl Server {
    /// Commands of a native owner that hosts other models' backends: `device-info`, and
    /// `backend FAMILY JSON` / `backend-select FAMILY JSON`, which forward one operation to that
    /// family's backend. Family `h3` is this process's own DiT (weight_backend). `backend-select`
    /// may load weights: H3's GPU weights are released first.
    #[cfg(feature="external-backends")]
    fn external(&mut self,args:&[String])->Result<Option<Value>> {
        if args.len()==1 && args[0]=="device-info" {
            let mut value=crate::host_cache::device_memory()?;
            let ordinal:i32=env::var("H3_CP_DEVICE").unwrap_or_else(|_|"0".into()).parse()?;
            value["component"]=json!("native_owner");
            value["device_uuid"]=json!(native_core_infra::device_context::device_uuid(ordinal)?);
            value["owner_pid"]=json!(std::process::id());
            value["owner_instance"]=json!(native_core_infra::process_identity::current());
            // Commands are serial: between two commands no H3 request is in flight.
            value["transaction_idle"]=json!(true);
            value["primary_model_loaded"]=json!(self.model.is_some());
            let model=self.model.as_ref().map_or(0,|m|m.allocated_model_bytes());
            let layout=self.runtime.as_ref().map_or(0,|r|r.allocated_request_bytes());
            value["primary_reclaimable_bytes"]=json!(model+layout);
            value["primary_retained_layouts"]=json!(usize::from(self.runtime.is_some()));
            value["primary_selection"]=json!(self.selected());
            value["host_cache"]=crate::host_cache::report();
            return Ok(Some(value));
        }
        if !args.first().is_some_and(|value|value=="backend" || value=="backend-select") {return Ok(None);}
        if args.len()!=3 {return Err("expected backend|backend-select FAMILY JSON".into());}
        if args[1]=="h3" {return self.weight_backend(&args[2]).map(Some);}
        if self.backends.as_ref().is_none_or(|b|!b.admits(&args[1])) {return Err("external backend is not admitted".into());}
        let released=if args[0]=="backend-select" && self.model.is_some() {Some(self.release_gpu()?)}else{None};
        // A failed backend operation may leave CUDA state behind: the owner stops and is replaced.
        self.poisoned=true;
        let mut result=self.backends.as_mut().unwrap().call(&args[1],&args[2])?;
        result["backend"]=json!(args[1]);
        result["primary_gpu_weights_released"]=json!(released.is_some());result["primary_gpu_release"]=json!(released);
        self.poisoned=false;
        Ok(Some(result))
    }
    #[cfg(feature="external-backends")]
    fn selected(&self)->Option<String> {
        let paths=self.paths.as_ref()?;
        self.selections.as_ref()?.iter().find(|(_,s)|&s.paths()==paths).map(|(name,_)|name.clone())
    }
    /// Drop the DiT and its layout from the GPU; its verified bytes stay in the pinned host cache.
    #[cfg(feature="external-backends")]
    fn release_gpu(&mut self)->Result<Value> {
        let cache=crate::host_cache::report();
        let Some(model)=self.model.take() else {
            self.runtime=None;self.paths=None;
            return Ok(json!({"component":"dit","gpu_weights_released":true,"already_evicted":true,"host_cache":cache}));
        };
        self.poisoned=true;
        let begun=Instant::now();
        crate::host_cache::synchronize()?;
        let before=crate::host_cache::device_memory()?;
        self.parked=Some(model.warm_load_cache());
        self.runtime=None;drop(model);
        self.paths=None;self.identity.clear();self.requests=0;self.layouts=0;self.initial_load=0.0;
        crate::host_cache::synchronize()?;
        let after=crate::host_cache::device_memory()?;
        let retained=crate::host_cache::report();
        if retained["pinned_bytes"]!=cache["pinned_bytes"] {return Err("host cache changed during GPU release".into());}
        self.poisoned=false;
        Ok(json!({"component":"dit","gpu_weights_released":true,"host_cache_retained":true,"host_cache":retained,
            "before":before,"after":after,"seconds":begun.elapsed().as_secs_f64()}))
    }
    /// H3's side of the standard residency protocol (core_infra.runtime.native_weights):
    /// warm pins a selection's DiT bytes in RAM, prefetch makes it the GPU model, evict drops it.
    #[cfg(feature="external-backends")]
    fn weight_backend(&mut self,input:&str)->Result<Value> {
        use crate::weight_residency::{inventory_row,reader_policy,Operation,HOST_BYTES};
        let operation=Operation::parse(input)?;
        let selections=self.selections.clone().ok_or("H3 weight residency requires H3_SWITCH_SELECTIONS")?;
        if !crate::host_cache::enabled()? {return Err("H3 weight residency requires H3_DIT_HOST_CACHE=1".into());}
        let owned=|mut value:Value|->Result<Value> {
            let ordinal:i32=env::var("H3_CP_DEVICE").unwrap_or_else(|_|"0".into()).parse()?;
            value["backend"]=json!("h3");value["owner_pid"]=json!(std::process::id());
            value["owner_instance"]=json!(native_core_infra::process_identity::current());
            value["device_uuid"]=json!(native_core_infra::device_context::device_uuid(ordinal)?);
            value["host_pinned_bytes"]=json!(crate::host_cache::report()["pinned_bytes"].as_u64().unwrap_or(0));
            Ok(value)
        };
        let (selection,recipe)=match &operation {
            Operation::Status{}=>return owned(json!({"busy":false,"failed":false,"phase":"idle",
                "model_loaded":self.model.is_some(),"selection":self.selected()})),
            Operation::Evict{}=>{let value=self.release_gpu()?;return owned(value);},
            Operation::Warm{selection,recipe_sha256}|Operation::Prefetch{selection,recipe_sha256,..}=>(selection.clone(),recipe_sha256.clone()),
        };
        let entry=selections.get(&selection).ok_or("H3 weight selection is not admitted")?;
        // Compare with the independently pinned manifest, never echo the caller's recipe.
        if recipe!=entry.manifest_sha256 {return Err("H3 weight recipe differs from the admitted selection".into());}
        let raw=crate::startup_trace::read(entry.model.join("manifest.json"))?;
        if !crate::weight_residency::valid_sha(&recipe) || format!("{:x}",<sha2::Sha256 as sha2::Digest>::digest(&raw))!=recipe {
            return Err("H3 model manifest changed".into());
        }
        // One GPU: the whole DiT. A CP rank: its own shards and the constants (Selection::payload).
        let payload=entry.payload()?;
        let (jobs,count,bytes)=(&payload.jobs,payload.count,payload.bytes);
        match operation {
            Operation::Warm{..}=>{
                self.poisoned=true;
                let report=crate::host_cache::warm_host(jobs)?;
                if report["cache"]["pinned_bytes"].as_u64().is_none_or(|n|n>HOST_BYTES as u64) {
                    return Err("H3 host residency exceeds its declaration".into());
                }
                self.poisoned=false;
                let row=inventory_row(&recipe,count,bytes,0,0,false)?;
                // Host warm copies nothing to the GPU (the CP coordinator sums this per rank).
                owned(json!({"component":"dit","host_weights_ready":true,"recipe_sha256":recipe,"selection":selection,
                    "device_bytes_uploaded":0,"host_cache":report,"reader_policy":reader_policy()?,"preload_inventory":{"schema":"native-preload-inventory-v1","components":[row],"dispatch_order":[]}}))
            },
            Operation::Prefetch{request_id,..}=>{
                let paths=entry.paths();
                let before=crate::host_cache::report();
                let started=native_core_infra::execution_start::monotonic_ns();
                let reused=self.model.is_some() && self.paths.as_ref()==Some(&paths);
                if !reused {
                    if self.model.is_some() {self.release_gpu()?;}
                    self.load(&paths)?;
                }
                let after=crate::host_cache::report();
                let delta=after["upload_bytes"].as_u64().unwrap_or(0).checked_sub(before["upload_bytes"].as_u64().unwrap_or(0))
                    .ok_or("H3 upload counter decreased")? as usize;
                // Every cached payload byte was copied; a CP rank's shard alignment gaps are zeroed
                // on the GPU, so its device extent is the inventory, not only the copied bytes.
                if delta!=if reused{0}else{payload.upload_bytes} {
                    return Err(format!("H3 uploaded {delta} bytes, its immutable payload is {}",payload.upload_bytes).into());
                }
                let delta=if reused{0}else{bytes};
                self.weight_generation=self.weight_generation.checked_add(1).ok_or("weight generation overflow")?;
                let row=inventory_row(&recipe,count,bytes,if reused{0}else{count},delta,true)?;
                owned(json!({"component":"dit","request_id":request_id,"generation":self.weight_generation,
                    "recipe_sha256":recipe,"selection":selection,"model_reused":reused,"reader_policy":reader_policy()?,
                    "payload_verified":true,"copy_complete":true,"gpu_prepare_complete":true,
                    "device_bytes_uploaded":delta,"upload_started_monotonic_ns":started,
                    "upload_completed_monotonic_ns":native_core_infra::execution_start::monotonic_ns(),
                    "host_cache":after,"preload_inventory":{"schema":"native-preload-inventory-v1","components":[row],
                        "dispatch_order":if delta>0{vec!["dit"]}else{Vec::new()}}}))
            },
            Operation::Status{}|Operation::Evict{}=>unreachable!(),
        }
    }
    fn load(&mut self, paths:&[String])->Result<Value> {
        if paths.len()!=3 {return Err("preload requires MODEL ROUTER DENSE".into());}
        if self.paths.as_ref().is_some_and(|current|current!=paths) {
            // A switching owner serves several admitted checkpoints, one at a time.
            #[cfg(feature="external-backends")]
            if self.selections.is_some() {self.release_gpu()?;}
            if self.paths.is_some() {return Err("public owner is already bound to a different checkpoint".into());}
        }
        if self.model.is_none() {
            // Idle hosted backends release their GPU weights before H3 loads its own.
            #[cfg(feature="external-backends")]
            if let Some(backends)=&self.backends {backends.yield_idle_backends()?;}
            self.poisoned=true;
            crate::pointwise_opt::begin()?;crate::bsa_pack::begin()?;
            #[cfg(feature="external-backends")]
            let parked=self.parked.take();
            #[cfg(not(feature="external-backends"))]
            let parked=None;
            // A context-parallel rank loads the CP package of the selection these paths name.
            #[cfg(feature="external-backends")]
            crate::weight_shards::select(self.selections.as_ref()
                .and_then(|all|all.values().find(|s|s.paths()==paths)).and_then(|s|s.package()));
            let model=ResidentModel::preload_cached(Path::new(&paths[0]),Path::new(&paths[2]),None,0,parked)?;
            self.initial_load=model.load_seconds();self.identity=model.identity()?;
            self.model=Some(model);self.paths=Some(paths.to_vec());self.poisoned=false;
        }
        Ok(json!({"component":"dit","model_load_count":1,"requests_completed":self.requests,
            "load_seconds":self.initial_load,"ownership":self.model.as_ref().unwrap().ownership_report()?}))
    }
    fn build_layout(&mut self,paths:&[String],output:&Path,input:&Path,prepared:&PreparedRequest)->Result<bool> {
        self.load(paths)?;
        if let Some(runtime)=&self.runtime {if runtime.prepared_fits(prepared)? {return Ok(false);}}
        self.poisoned=true;
        self.runtime=None;
        self.runtime=Some(Runtime::new_shared(Path::new(&paths[0]),Path::new(&paths[1]),
            Path::new(&paths[2]),output,input,self.model.clone())?);
        self.layouts+=1;self.poisoned=false;Ok(true)
    }
    fn request(&mut self,args:&[String])->Result<Value> {
        #[cfg(feature="external-backends")]
        if let Some(value)=self.external(args)? {return Ok(value);}
        match args.first().map(String::as_str) {
            Some("preload") if args.len()==4 => return self.load(&args[1..]),
            Some("await-release") if args.len()==1 => return Ok(json!({"component":"dit","released":true})),
            Some("verify-gpu-weights") if args.len()==1 => {
                return self.model.as_ref().ok_or("no public model is resident")?.verify_loaded_payload();
            },
            Some("prepare-layout") => {
                if args.len()!=7 {return Err("expected prepare-layout MODEL ROUTER DENSE OUTPUT NFE REQUEST".into());}
                let prepared=PreparedRequest::read(Path::new(&args[6]))?;
                if args[5].parse::<usize>()?!=prepared.nfe()? {return Err("prepared NFE differs from request".into());}
                if prepared.is_windowed() || prepared.transaction()?.is_some() {
                    return Err("public entry accepts complete official-partition requests".into());
                }
                let output=Path::new(&args[4]);
                if !output.is_absolute() || output.exists() {return Err("layout output must be a fresh absolute path".into());}
                let rebuilt=self.build_layout(&args[1..4],output,prepared.input_root(),&prepared)?;
                return Ok(json!({"component":"dit","prepared":true,"layout_rebuilt":rebuilt,"forward_executed":false}));
            },
            _=>(),
        }
        if args.len()!=7 || args[4]!="generate" {return Err("expected MODEL ROUTER DENSE OUTPUT generate NFE REQUEST".into());}
        let input=Path::new(&args[6]);let output=Path::new(&args[3]);
        if !output.is_absolute() || output.exists() {return Err("output must be a fresh absolute path".into());}
        let prepared=PreparedRequest::read(input)?;
        let nfe=prepared.nfe()?;
        if args[5].parse::<usize>()?!=nfe || prepared.structure_only() || prepared.is_windowed() || prepared.transaction()?.is_some() {
            return Err("public generation requires real inputs and a complete official schedule".into());
        }
        // No hosted backend may still compute on this GPU.
        #[cfg(feature="external-backends")]
        if let Some(backends)=&self.backends {backends.check_other_backends(false)?;}
        let started=Instant::now();
        crate::debug_audit::begin()?;crate::pointwise_opt::begin()?;crate::bsa_pack::begin()?;
        profile::begin_request(self.requests)?;
        let rebuilt=self.build_layout(&args[..3],output,input,&prepared)?;
        self.poisoned=true;
        let runtime=self.runtime.as_mut().ok_or("public request layout missing")?;
        runtime.reset_prepared(prepared,output)?;
        if runtime.nfe()!=nfe {return Err("request NFE differs from resident schedule".into());}
        let first_dit=native_core_infra::execution_start::Capture::begin();
        let mut report=runtime.execute("generate",nfe)?;
        if let Some(marker)=first_dit.report()?{report["first_dit_start"]=marker;}
        if report["passed"]!=true {return Err("public native execution failed its output gate".into());}
        let packing=crate::bsa_pack::finish(runtime.sparse_calls_expected()?)?;
        if runtime.model_identity()?!=self.identity {return Err("resident model identity changed during generation".into());}
        self.requests+=1;
        let details=json!({"component":"dit","model_load_count":1,"requests_completed":self.requests,
            "initial_model_load_seconds":self.initial_load,"layout_build_count":self.layouts,
            "layout_rebuilt":rebuilt,"request_wall_seconds":started.elapsed().as_secs_f64(),
            "weights_identity_sha256":self.identity,"bsa_pack":packing,
            "sparse_attention":runtime.sparse_attention_report()?,"profile":profile::finish()?,
            "numerical_acceptance":"external SGLang latent comparison required"});
        report["resident"]=details.clone();report["context_parallel"]=runtime.cp_report();
        fs::write(output.join("report.json"),serde_json::to_vec_pretty(&report)?)?;
        runtime.release_deferred_weight_cache()?;
        self.poisoned=false;Ok(details)
    }
}
struct SocketGuard(PathBuf);
impl Drop for SocketGuard {fn drop(&mut self){let _=fs::remove_file(&self.0);}}
fn run()->Result<()> {
    let args:Vec<String>=env::args().collect();
    if args.len()==3 && args[1]=="check-request" {
        let prepared=PreparedRequest::read(Path::new(&args[2]))?;
        println!("{}",json!({"passed":true,"gpu_requested":false,"workflow":prepared.workflow()?,"nfe":prepared.nfe()?}));
        return Ok(());
    }
    if args.len()!=3 || args[1]!="serve" {return Err("usage: h3-model-run serve SOCKET".into());}
    crate::native::cp_select_device_from_environment()?;
    let socket=PathBuf::from(&args[2]);
    if socket.exists(){return Err("socket already exists".into());}
    if let Some(parent)=socket.parent(){fs::create_dir_all(parent)?;}
    let listener=UnixListener::bind(&socket)?;let _guard=SocketGuard(socket);
    let mut server=Server::default();
    #[cfg(feature="external-backends")]
    {
        server.backends=native_core_infra::native_backend::Registry::from_environment()?;
        server.selections=crate::weight_residency::configured()?;
    }
    for connection in listener.incoming() {
        let mut stream=connection?;
        let result=(||->Result<Value>{
            let mut line=String::new();BufReader::new(&stream).take(1048577).read_line(&mut line)?;
            if line.len()>1<<20 || !line.ends_with('\n'){return Err("invalid newline-delimited request".into());}
            let value:Value=serde_json::from_str(&line)?;
            server.request(&serde_json::from_value::<Vec<String>>(value["args"].clone())?)
        })();
        let failed=result.is_err();
        let reply=match result {
            Ok(details)=>json!({"ok":true,"error":Value::Null,"details":details}),
            Err(error)=>json!({"ok":false,"error":error.to_string(),"details":{"component":"dit","recoverable":!server.poisoned}}),
        };
        writeln!(stream,"{}",serde_json::to_string(&reply)?)?;stream.flush()?;
        if failed && server.poisoned {
            eprintln!("owner request failed: {}",reply["error"]);
            return Err("public owner stopped after a CUDA-phase failure".into());
        }
    }
    Ok(())
}
pub fn main(){if let Err(error)=run(){eprintln!("{error}");std::process::exit(1);}}
