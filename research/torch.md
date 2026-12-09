# Training and PyTorch checkpoints

## Tensor backend

`tch` exposes LibTorch tensors, autograd, and AdamW. Version 0.19.0 pairs with LibTorch 2.6.0, which matches the Python baseline in this workspace. Test with the installed PyTorch libraries during migration. Package a compatible LibTorch build for standalone use. [tch 0.19.0 setup](https://docs.rs/crate/tch/0.19.0)

The original training command uses CUDA with bfloat16 autocast. Check the autocast dtype, the three learning-rate groups, and global gradient clipping. Compare one optimizer update against Python on a fixed batch. [tch AdamW](https://docs.rs/tch/latest/tch/nn/struct.AdamW.html), [tch optimizer API](https://docs.rs/tch/latest/tch/nn/struct.Optimizer.html)

Use the TorchVision 0.21 definitions to map the feature extractors and pretrained tensors. The project takes the feature maps from ResNet-18, ResNet-34, and ConvNeXt-Tiny before their classification heads. Preserve ConvNeXt's layer scale and row stochastic depth in training. Preserve ResNet's running batch-normalization buffers for inference and resume. [TorchVision ConvNeXt source](https://raw.githubusercontent.com/pytorch/vision/v0.21.0/torchvision/models/convnext.py), [TorchVision ResNet source](https://raw.githubusercontent.com/pytorch/vision/v0.21.0/torchvision/models/resnet.py)

Check parameter names and shapes across all three backbones. Then compare logits.

## Legacy checkpoint import

The project's `.pt` files carry model configuration and nested tensor maps. `last.pt` also carries the AdamW state and step. `tch::nn::VarStore` loads named tensors, and its save method writes either safetensors or the LibTorch C++ format. The complete project checkpoint needs a separate reader. [tch VarStore API](https://docs.rs/tch/latest/tch/nn/struct.VarStore.html)

Candle's pickle module exposes the decoded object tree and reads tensors from a named state dictionary. Its tensor discovery can skip unrecognized entries. Validate the entire object tree and require each expected tensor by name, shape, and dtype. Include legacy files with and without a locator. Keep the existing test for a checkpoint that requests an arbitrary Python call. [Candle checkpoint reader source](https://docs.rs/candle-core/latest/src/candle_core/pickle.rs.html)

For resume, map the Python optimizer's parameter IDs to the original parameter group order. Restore the first and second moments and each parameter's step. Then compare the next update. Preserve the weights-only resume path when the user resets the schedule or changes the shape of the locator head. [PyTorch 2.6 optimizer source](https://raw.githubusercontent.com/pytorch/pytorch/v2.6.0/torch/optim/optimizer.py)

The public `tch::nn::Optimizer` API has no state import or export. Full resume requires either an explicit AdamW implementation with serializable tensor state or a LibTorch binding that imports and exports those fields. [tch optimizer API](https://docs.rs/tch/latest/tch/nn/struct.Optimizer.html)
