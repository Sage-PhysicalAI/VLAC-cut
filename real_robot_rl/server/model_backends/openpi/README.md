# VLARLKit OpenPI Backend

OpenPI model backend for VLARLKit. This package keeps OpenPI-specific
dependencies and model code outside the core `vlarlkit` package while still
running training in the main `torchrun` process.

Follow the [server installation guide](../../README.md#install) to prepare the
pinned OpenPI checkout and its Transformers compatibility patch. The server
launcher adds this backend to the training import path.
