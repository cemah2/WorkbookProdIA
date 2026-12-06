# Releases

One manifest per published version, `vN.json`, written by
`python -m trivision_serve.release check` (the `manifest.json` of the model folder), copied
here and committed BEFORE the tag. The heavy files (`model.onnx`, `reference.npz`) are
attached to the GitHub Release of the same tag; the release workflow checks them against
the manifest of this folder before it builds the image.
