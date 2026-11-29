# Stage A diagnostic (public source snapshot)

The original read-only audit is preserved. The public regression fixture is **synthetic**, not the observed per-video report; it uses the historical validator's dataset identifiers and frozen plan constant as schema keys only. Its counts and receipt digests are artificial. It must not be used as research evidence. The private installation and its report remain unchanged.

Run `python -m unittest -v test_audit_spatial` from this directory. To audit the actual private experiment, run `python audit_spatial.py --input <local spatial_result.json> --output <new output directory>`. See `../findings/v0.35.0/README.md` for the observed aggregate research findings.
