# Release checklist

This source-only draft is exported from E:/npmvslam at commit 9554996. The export does not contain Git history.

Before publishing:

- Audit all source files and Git history for credentials, personal data and private paths. Scripts, configurations and older documentation contain machine-specific paths.
- Verify the copyright and license chain for included code, dependencies, datasets and pretrained weights.
- Produce a complete pinned environment from the tested installation. Vendor dependencies, datasets, pretrained weights, DLLs and PYDs are excluded from this source snapshot.
- Build on a clean Windows machine and record exact Python, PyTorch, CUDA, compiler and tiny-cuda-nn versions. Verify required external weights and extensions.
- Replace or document local path and interpreter defaults and verify all dataset layouts.
- Run the 26-frame quickstart and full 2000-frame experiment on a clean installation. Verify evaluation and saved configuration.
- Verify timing, metrics, seed and evaluation protocol against retained experiment records.
- Verify author, affiliation, acknowledgements and BibTeX metadata.
- Review claims and dependencies before publishing. Linux installation of this Windows implementation has not been verified.
