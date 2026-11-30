# Environments

The release checks were run with Python 3.11.4 and the packages pinned in
`checks-pinned.txt`. A C++17 compiler (`g++`) is needed for the native graph and
support-union kernels. The check runner confines generated libraries and logs
to a new workspace, uses one numerical thread per process, and hides CUDA.

Python 3.10 is insufficient for two historical gastric files that use Python
3.11 tuple-unpacking syntax in subscripts. Use Python 3.11 for source validation
and historical replay. This release does not rewrite that syntax.

`paad-recorded.txt`, `gastric-recorded.txt` and `coad-recorded/` are records from
the actual study environments, not a combined environment lock. Do not install
all three into one environment and assume that old model pickles remain
compatible. Keep each full reproduction environment separate.

The full WSI pipeline additionally needs the appropriate PyTorch/CUDA stack,
torchvision, timm, OpenSlide library and Python binding, h5py and the authorized
UNI2-h checkpoint. Install these according to the corresponding study record
and local GPU platform. No weights, native binary libraries or entire virtual
environments are included in this package.

The release was tested using the installed recorded environment. Fresh package
downloads, GPU encoding and all-patient model training were not rerun here.
