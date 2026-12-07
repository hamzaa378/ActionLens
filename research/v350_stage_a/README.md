# ActionLens v0.35 Stage A — post-hoc spatial recognition diagnostic add-on

Standalone, standard-library-only diagnostic of the completed v0.34 frozen training pilot. This is not an integrated ActionLens source release. The prior source archive was unavailable in the current chat. No changes to the installed application, model weights, datasets, or policies are made. The reference JSON is reconstructed from the final report printed in the user's Windows transcript, not a byte-for-byte copy of the original JSON file.

## Windows
Extract this ZIP into a separate folder. From that folder, use the installed ActionLens virtual environment Python (or Python 3.12) to run `python -m unittest -v test_audit_spatial` and `python audit_spatial.py --input <ActionLens>\reports\v340\spatial_result.json --output <new diagnostic folder>`. The output directory must not already exist. The input is never changed. No GPU or third-party libraries are needed.

Outputs: diagnostic.json, policies.csv, duration_strata.csv, participant_comparison.csv, lopo_gain1.csv, lopo_gain2.csv. The script checks the known frozen plan fingerprint, participant IDs, replay, flags, count arithmetic, matched baseline and aggregate consistency. It does not verify raw media or prediction-cache receipts against underlying files. All results are post-hoc, training-only and not independent. True action duration is not available to a deployed classifier and must not be used as a routing input. The LOPO selection is a descriptive robustness check, not an unbiased benchmark.

Expected on supplied reference: 320 anchors, 233 eligible, baseline 133/233, LOPO gain>=1 128/233, gain>=2 133/233. Keep center_long70 as the reference. Next integrated source milestone requires the original v0.34 release ZIP and access to anchor-level prediction caches, followed by predeclared confidence-based routing and testing on genuinely unseen participant data.
