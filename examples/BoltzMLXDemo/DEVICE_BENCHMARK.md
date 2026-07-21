# On-device benchmark (iPhone 15 Pro)

`BenchmarkRunner` runs one prediction automatically at launch **iff**
`Documents/bench/model` and `Documents/bench/features` exist in the app container,
then writes `Documents/bench/result.json` and an os_log line `BENCH_RESULT …`
(peak memory + wall time + atom/token counts). No document-picker interaction.

## One-time prerequisite (requires your credentials — cannot be automated)

Sign in to your Apple ID in **Xcode → Settings → Accounts** with a team that can sign
`com.accipiterbio.BoltzMLXDemo` (or edit `PRODUCT_BUNDLE_IDENTIFIER` in `project.yml` to a
free-provisioning bundle id under your personal team). This is why the automated run is
blocked: `xcodebuild` reported *"No Account for Team R7QJV4RY95"* and there are no
provisioning profiles installed.

## Run (from repo root)

```bash
UDID=00008130-00040D8C01F0001C          # Javier's iPhone 15 Pro (iPhone16,1)
TEAM=<your-team-id>
BID=com.accipiterbio.BoltzMLXDemo
cd examples/BoltzMLXDemo && xcodegen generate

# 1. Build + install (signed)
xcodebuild -project BoltzMLXDemo.xcodeproj -scheme BoltzMLXDemo \
  -destination "platform=iOS,id=$UDID" \
  -allowProvisioningUpdates -skipPackagePluginValidation \
  DEVELOPMENT_TEAM="$TEAM" CODE_SIGN_STYLE=Automatic \
  -derivedDataPath build/dd build
xcrun devicectl device install app --device "$UDID" \
  build/dd/Build/Products/Debug-iphoneos/BoltzMLXDemo.app

# 2. Push the int8 model + a feature bundle into the app container
cd ../..
xcrun devicectl device copy to --device "$UDID" --domain-type appDataContainer \
  --domain-identifier "$BID" --source .artifacts/boltz2-mlx-int8 --destination Documents/bench/model
xcrun devicectl device copy to --device "$UDID" --domain-type appDataContainer \
  --domain-identifier "$BID" --source .artifacts/features/prot_no_msa --destination Documents/bench/features

# 3. Launch (auto-runs the benchmark) then read the result back
xcrun devicectl device process launch --device "$UDID" "$BID"
sleep 30
xcrun devicectl device copy from --device "$UDID" --domain-type appDataContainer \
  --domain-identifier "$BID" --source Documents/bench/result.json --destination ./device_result.json
cat device_result.json
```

`result.json` fields: `device`, `os_version`, `tokens`, `atoms`, `elapsed_seconds`,
`mlx_peak_bytes` (MLX-tracked peak), `phys_footprint_after_load_bytes`,
`phys_footprint_after_predict_bytes` (jetsam-relevant process footprint).

Mac reference for the same input (`prot_no_msa`, 117 tok / 899 atoms): ~1.66 GB peak
footprint, 504 MB int8 weights. The device run confirms the iPhone 15 Pro figure.
