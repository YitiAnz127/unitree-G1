# Holosoma G1 locomotion weights

The two ONNX files use a 100-dimensional observation and 29 joint outputs. `g1_sim.py` applies the joint order, PD gains and gait phase expected by the corresponding policy. We obtained the FastSAC baseline from the upstream repository and the PPO comparison from the pinned Hugging Face repository. For each model we verified that both hosts publish the same bytes. The files retain the accompanying Apache-2.0 license and NOTICE.

| File | Bytes | SHA256 |
| --- | ---: | --- |
| `fastsac_g1_29dof.onnx` | 895618 | `8346fd90778439395922a8c7256f24125ae84b8dea949128bac9e23c02bc7717` |
| `ppo_g1_29dof.onnx` | 882235 | `c9d310f479c2da1e86f468de24f64e102a2a275c14eed0fa341473612d942294` |

[Original GitHub release tree](https://github.com/amazon-far/holosoma/tree/69920d1e6715e7965f92098c0e5b9dfabbf18135/src/holosoma_inference/holosoma_inference/models/loco/g1_29dof) · [Hugging Face model files](https://huggingface.co/nepyope/holosoma_locomotion/tree/a5eaedd54270ef2d457bd395af0e15574f281e57)
