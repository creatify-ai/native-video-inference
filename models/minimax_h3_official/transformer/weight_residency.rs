//! H3 declarations for the standard native weight residency protocol (real-time switching).
//! The owner (server.rs, feature `external-backends`) answers `backend h3 JSON` with these
//! operations; weight loading itself stays in the resident model loader and its pinned host cache.
use crate::Result;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::BTreeMap, path::{Path, PathBuf}};

/// Device bytes one H3 DiT selection may occupy on one GPU (FL2VA 43.2 GB, Ref2VA 44.1 GB), and on
/// each GPU of a context-parallel pair: its half of the shards, the constants and the gather workspace.
pub const DEVICE_BYTES: usize = 48usize << 30;
pub const CP2_DEVICE_BYTES: usize = 32usize << 30;
pub fn device_bytes() -> Result<usize> {
    Ok(if cp_world()? == 1 { DEVICE_BYTES } else { CP2_DEVICE_BYTES })
}
fn cp_world() -> Result<usize> {
    let world: usize = std::env::var("H3_CP_WORLD").unwrap_or_else(|_| "1".into()).parse()?;
    if world != 1 && world != 2 { return Err("switching H3 runs on one GPU or a context-parallel pair".into()); }
    Ok(world)
}
/// Pinned host bytes for every admitted selection's DiT payload together.
pub const HOST_BYTES: usize = 96usize << 30;

/// One admitted DiT checkpoint: the `preload MODEL ROUTER DENSE` paths and its manifest identity;
/// on a context-parallel pair also its CP package (weight_shards.rs `configured`).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Selection { pub model: PathBuf, pub router: PathBuf, pub dense: PathBuf, pub manifest_sha256: String,
                       #[serde(default)] pub shards: Option<Shards> }
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shards { pub root: PathBuf, pub manifest_sha256: String, #[serde(default)] pub slices_sha256: Option<String> }
impl Selection {
    pub fn paths(&self) -> Vec<String> {
        [&self.model, &self.router, &self.dense].iter().map(|p| p.to_string_lossy().into_owned()).collect()
    }
    /// The CP package this selection loads (weight_shards::select).
    pub fn package(&self) -> Option<Value> {
        self.shards.as_ref().map(|s| {
            let mut value = json!({"root": s.root.to_string_lossy(), "manifest_sha256": s.manifest_sha256});
            if let Some(slices) = &s.slices_sha256 { value["slices_sha256"] = json!(slices); }
            value
        })
    }
    /// What this rank keeps of the selection: the host-cache jobs it pins and uploads, and its
    /// inventory (tensor count and bytes). One GPU: every file-backed tensor. A CP rank: its own
    /// shards, counted as one tensor per group (rank_shard_extent), and the constants every rank keeps.
    pub fn payload(&self) -> Result<Payload> {
        let raw = crate::startup_trace::read(self.model.join("manifest.json"))?;
        let mut manifest: Value = serde_json::from_slice(&raw)?;
        let weights_root = manifest.get("shared_weights").and_then(|v| v["root"].as_str()).map(PathBuf::from)
            .unwrap_or_else(|| self.model.clone());
        let constants = constant_jobs(&self.model, &manifest)?;
        let constant_bytes = constants.iter().map(|j| j.bytes).sum::<usize>();
        let Some(package) = self.package() else {
            let mut jobs = weight_jobs(&weights_root, &manifest)?;
            jobs.extend(constants);
            let bytes = jobs.iter().map(|j| j.bytes).sum::<usize>();
            return Ok(Payload { count: jobs.len(), bytes, upload_bytes: bytes, jobs });
        };
        manifest["weight_sharding"] = package;
        let (mut jobs, _, _) = crate::native::rank_shard_jobs(&manifest, &weights_root)?;
        let (groups, shard_bytes) = crate::native::rank_shard_extent(&manifest)?;
        let count = groups + constants.len();
        jobs.extend(constants);
        let upload_bytes = jobs.iter().map(|j| j.bytes).sum::<usize>();
        Ok(Payload { jobs, count, bytes: shard_bytes + constant_bytes, upload_bytes })
    }
}
pub struct Payload { pub jobs: Vec<crate::weight_loader::Job>, pub count: usize, pub bytes: usize, pub upload_bytes: usize }

/// H3_SWITCH_SELECTIONS / H3_SWITCH_SELECTIONS_SHA256: {"schema": "h3-switch-selections-v1",
/// "selections": {name: Selection}}. Each model manifest is checked against its pinned SHA-256.
pub fn configured() -> Result<Option<BTreeMap<String, Selection>>> {
    let (path, sha) = match (std::env::var("H3_SWITCH_SELECTIONS"), std::env::var("H3_SWITCH_SELECTIONS_SHA256")) {
        (Err(_), Err(_)) => return Ok(None),
        (Ok(path), Ok(sha)) => (path, sha),
        _ => return Err("H3 switch selections path/SHA must be supplied together".into()),
    };
    let raw = std::fs::read(&path)?;
    if sha256(&raw) != sha { return Err("H3 switch selections changed".into()); }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct File { schema: String, selections: BTreeMap<String, Selection> }
    let file: File = serde_json::from_slice(&raw)?;
    if file.schema != "h3-switch-selections-v1" || file.selections.is_empty() || file.selections.len() > 8 {
        return Err("H3 switch selections schema differs".into());
    }
    let world = cp_world()?;
    for (name, selection) in &file.selections {
        if !valid_name(name) || !valid_sha(&selection.manifest_sha256)
            || [&selection.model, &selection.router, &selection.dense].iter().any(|p| !p.is_absolute()) {
            return Err("invalid H3 switch selection".into());
        }
        if sha256(&std::fs::read(selection.model.join("manifest.json"))?) != selection.manifest_sha256 {
            return Err(format!("H3 selection {name} model manifest differs from its pin").into());
        }
        match (&selection.shards, world) {
            (None, 1) => (),
            (Some(shards), 2) => {
                if !shards.root.is_absolute() || !valid_sha(&shards.manifest_sha256)
                    || shards.slices_sha256.as_ref().is_some_and(|s| !valid_sha(s)) {
                    return Err(format!("invalid H3 selection {name} CP package").into());
                }
                if sha256(&std::fs::read(shards.root.join("manifest.json"))?) != shards.manifest_sha256 {
                    return Err(format!("H3 selection {name} CP manifest differs from its pin").into());
                }
                if let Some(slices) = &shards.slices_sha256 {
                    if sha256(&std::fs::read(shards.root.join("slices.json"))?) != *slices {
                        return Err(format!("H3 selection {name} CP slices differ from their pin").into());
                    }
                }
            },
            _ => return Err(format!("H3 selection {name}: a CP package exactly when the owner is context parallel").into()),
        }
    }
    Ok(Some(file.selections))
}

fn sha256(bytes: &[u8]) -> String { use sha2::Digest; format!("{:x}", sha2::Sha256::digest(bytes)) }
pub fn valid_sha(value: &str) -> bool { value.len() == 64 && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) }
fn valid_name(value: &str) -> bool {
    !value.is_empty() && value.len() <= 64 && value.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

fn job(base: &Path, value: &Value) -> Result<crate::weight_loader::Job> {
    let spec = crate::TensorSpec::parse(value)?;
    Ok(crate::weight_loader::Job::new(base, &spec.file, spec.bytes, spec.sha256)?)
}
/// The weights the unsharded loader uploads, from `weights_root` (a shared weight root when the
/// manifest names one).
fn weight_jobs(weights_root: &Path, manifest: &Value) -> Result<Vec<crate::weight_loader::Job>> {
    manifest["weights"].as_object().ok_or("model weight map missing")?.values().map(|value| job(weights_root, value)).collect()
}
/// What every rank uploads whole, from the model root: buffers and final modulations. Generated
/// zero-step modulation and request buffers are not host-to-device payload.
fn constant_jobs(root: &Path, manifest: &Value) -> Result<Vec<crate::weight_loader::Job>> {
    let mut jobs = Vec::new();
    for value in manifest["buffers"].as_object().ok_or("model buffer map missing")?.values() { jobs.push(job(root, value)?); }
    for step in manifest["steps"].as_array().ok_or("final modulation steps missing")? { jobs.push(job(root, &step["final_modulation"])?); }
    if let Some(plans) = manifest.get("final_modulation_plans") {
        for plan in plans.as_array().ok_or("final modulation plans missing")? {
            for value in plan["steps"].as_array().ok_or("plan steps missing")? { jobs.push(job(root, value)?); }
        }
    }
    Ok(jobs)
}

/// The DiT loader's effective bounded reader policy (H3_MODEL_LOAD_*), in the framework's fields.
pub fn reader_policy() -> Result<Value> {
    let policy = crate::weight_loader::Config::from_env()?.ok_or("H3 bounded reader policy missing")?;
    Ok(json!({"workers": policy.workers, "chunk_bytes": policy.chunk_bytes,
              "pinned_slots": policy.pinned_slots, "budget_bytes": policy.budget_bytes}))
}

pub fn inventory_row(manifest_sha: &str, count: usize, bytes: usize, uploaded_count: usize, uploaded_bytes: usize, copy: bool)
    -> Result<Value> {
    if uploaded_count > count || uploaded_bytes > bytes {
        return Err(format!("H3 copy exceeds its immutable inventory: uploaded={uploaded_count}/{uploaded_bytes}, declared={count}/{bytes}").into());
    }
    let ordinal: i32 = std::env::var("H3_CP_DEVICE").unwrap_or_else(|_| "0".into()).parse()?;
    let mut row = json!({"name": "dit", "priority": 1, "manifest_sha256": manifest_sha,
        "tensor_count": count, "payload_bytes": bytes, "host_ready": true,
        "verified_tensor_count": count, "verified_payload_bytes": bytes,
        "device_uuid": native_core_infra::device_context::device_uuid(ordinal)?,
        "reader_policy": reader_policy()?});
    if copy {
        row["resident_tensor_count"] = count.into(); row["resident_payload_bytes"] = bytes.into();
        row["uploaded_tensor_count"] = uploaded_count.into(); row["uploaded_payload_bytes"] = uploaded_bytes.into();
        row["reused_tensor_count"] = (count - uploaded_count).into(); row["reused_payload_bytes"] = (bytes - uploaded_bytes).into();
        row["copy_complete"] = true.into();
    }
    Ok(row)
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Operation {
    Warm { selection: String, recipe_sha256: String },
    /// `preload_components`, when the framework names them, can only be H3's one component.
    Prefetch { selection: String, recipe_sha256: String, request_id: String, device_budget_bytes: usize,
               #[serde(default)] preload_components: Option<Vec<String>> },
    Evict {},
    Status {},
}
impl Operation {
    pub fn parse(input: &str) -> Result<Self> {
        if input.is_empty() || input.len() > native_core_infra::backend_abi::MAX_REQUEST_BYTES {
            return Err("H3 weight request extent differs".into());
        }
        let value: Self = serde_json::from_str(input)?;
        if let Self::Warm { selection, recipe_sha256 } | Self::Prefetch { selection, recipe_sha256, .. } = &value {
            if !valid_name(selection) || !valid_sha(recipe_sha256) { return Err("H3 weight selection/recipe differs".into()); }
        }
        if let Self::Prefetch { request_id, device_budget_bytes, preload_components, .. } = &value {
            if request_id.is_empty() || request_id.len() > 256 || *device_budget_bytes < device_bytes()? {
                return Err("H3 prefetch requires a ticket and its full device reservation".into());
            }
            if preload_components.as_ref().is_some_and(|names| names.len() != 1 || names[0] != "dit") {
                return Err("H3 preloads only its DiT component".into());
            }
        }
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn operations_require_a_selection_recipe_and_full_reservation() {
        let mut value = json!({"op": "prefetch", "selection": "fl2va", "recipe_sha256": "a".repeat(64),
            "request_id": "successor", "device_budget_bytes": DEVICE_BYTES});
        assert!(matches!(Operation::parse(&value.to_string()).unwrap(), Operation::Prefetch { .. }));
        value["preload_components"] = json!(["dit"]);
        assert!(Operation::parse(&value.to_string()).is_ok());
        value["preload_components"] = json!(["dit", "router"]);
        assert!(Operation::parse(&value.to_string()).is_err());
        value.as_object_mut().unwrap().remove("preload_components");
        for field in ["request_id", "device_budget_bytes", "recipe_sha256", "selection"] {
            let mut invalid = value.clone(); invalid.as_object_mut().unwrap().remove(field);
            assert!(Operation::parse(&invalid.to_string()).is_err());
        }
        value["device_budget_bytes"] = json!(DEVICE_BYTES - 1);
        assert!(Operation::parse(&value.to_string()).is_err());
        assert!(matches!(Operation::parse(r#"{"op":"evict"}"#).unwrap(), Operation::Evict {}));
        for selection in ["", "../fl2va", "FL2VA", "fl2va/normal"] {
            assert!(Operation::parse(&json!({"op": "warm", "selection": selection, "recipe_sha256": "a".repeat(64)}).to_string()).is_err());
        }
        assert!(Operation::parse(&json!({"op": "warm", "selection": "fl2va", "recipe_sha256": "A".repeat(64)}).to_string()).is_err());
        assert!(Operation::parse(r#"{"op":"evict","selection":"fl2va"}"#).is_err());
    }
}
