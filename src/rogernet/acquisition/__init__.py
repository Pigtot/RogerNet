# ------------------------------------------------------------
# rogernet.acquisition — get real tennis data onto this Mac, honestly.
#
# Module map:
#   inventory.py  -> data/inventory/inventory.json: one record per local file
#                    (source, exact revision, bytes, SHA-256, provenance)
#   budget.py     -> transfer budget (default 5 GB) shared by all downloads
#   hf.py         -> Hugging Face datasets: discover tree + revision, plan, fetch
#   selectors.py  -> choose a small subset (e.g. smallest CalTennis session)
#   git_source.py -> GitHub repos (shallow clone, commit recorded)
#   youtube.py    -> yt-dlp, ONLY for Creative-Commons or own-upload videos
#   http.py       -> direct HTTP with an explicit permission basis, atomic writes
#   local.py      -> import a local MP4/MOV without moving it
#   report.py     -> plain-language acquisition report
#
# Rule of thumb: plan first (exact files + bytes), then fetch within budget,
# then hash + probe everything. Acquisition only "succeeds" when the videos
# actually decode and match their recorded metadata (see rogernet.video.probe).
# ------------------------------------------------------------
