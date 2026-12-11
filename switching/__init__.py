"""Real-time model switching: official H3, Wan 2.1 and LTX 2.5 in one native owner process.

One process per GPU set owns every model's weights and computes every request. H3's DiT server is
that process: it hosts the other models' native backends (models/minimax_h3_official/transformer,
feature `external-backends`). `core_infra.runtime.resident_service.ResidentModelService` schedules
requests and moves weights: while one request decodes, the next request's model loads.

owner.py   the owner process and the command/identity protocol the framework drives
wan21.py   Wan 2.1 registration (native backend `wan21`)
ltx25.py   LTX 2.5 registration (native backend `ltx25`)
compose.py CPU-only: the backend manifest, initializations and registrations from prepared models
service.py one ResidentModelService over the registered models
"""
