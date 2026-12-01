# Protected mounting baseline

This directory preserves the probe mounting correction that existed before
normal rigid fits and working marker-offset corrections were separated.

- `palhd3_frames.csv`: mounted marker geometry in probe CAD coordinates.
- `provenance.json`: original measurement sources and fit metadata.
- `alignment_reference.yaml`: archival copy of the then-active alignment and tip offset.
- `manifest.json`: SHA-256 checksums of those three reference files.

The viewer must never save calibration outputs here. Normal `--save` changes
rigid alignment and mappings. `--correct-markers-offset --save` starts from
this baseline and writes replaceable corrected geometry in the parent directory.
Do not apply the archival tip offset in addition to the current CAD alignment.
