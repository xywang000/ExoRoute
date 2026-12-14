<div align="center">

<img src="assets/banner.gif" width="100%" alt="ExoRoute">

<br>

**Xingyue Wang<sup>1</sup>, Jiun Tian Hoe<sup>1</sup>, Ping Hu<sup>2,3,&#42;</sup>, Yap-Peng Tan<sup>1,2</sup>**
<br>
<sup>1</sup>Nanyang Technological University, Singapore &nbsp;&nbsp;
<sup>2</sup>VinUniversity, Vietnam &nbsp;&nbsp;
<sup>3</sup>University of Electronic Science and Technology of China, China
<br>
<sub><sup>&#42;</sup>Corresponding author</sub>

<br>

**AAAI 2027** &nbsp;|&nbsp; [**arXiv**](https://arxiv.org/abs/2612.13049)

</div>

---

ExoRoute generates egocentric videos from a single exocentric video, without target-view camera pose or seed frames, by conditioning Wan2.2 on activity context extracted from the exocentric view.

<p align="center">
  <img src="assets/demo.gif" width="100%" alt="ExoRoute demos">
</p>

<p align="center">
  <img src="assets/qualitative.png" width="100%" alt="Qualitative comparison on EgoExo4D">
</p>

## Code

We release the training and inference code for semantic-context conditioning in ExoRoute. Qwen3-VL features of the exocentric clip are mapped onto the Wan2.2 latent grid and injected through temporally aligned cross-attention.

```text
feature_extraction/
  extract_semantic_context.py   Qwen3-VL hidden states (semantic context)
  extract_activity_attention.py Qwen3-VL prompt-to-video attention (activity saliency)
loaders/clip_dataset.py         Clip-aligned dataset
wan/modules/model.py            Wan2.2 with temporally aligned cross-attention
configs/                        EgoExo4D and Assembly101 configs
train.py                        Training
generate.py                     Generation
```

### Environment

```bash
conda create -n exoroute python=3.10 -y
conda activate exoroute
pip install torch==2.5.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Download [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) and set `model_path` and `vae_path` in the config.

### Data

Clips have 17 synchronized frames at 320×320 and are named by their first and last frame (`00000_00016`). Paths in the configs are relative to the repository root.

```text
data/egoexo4d/                  # `datadir` in the config
  exo_frames/{train,test}/{video_id}/{frame_id:05d}.jpg
  ego_frames/{train,test}/{video_id}/{frame_id:05d}.jpg
  qwen_features/{train,test}/{video_id}/{start:05d}_{end:05d}.pt
```

Extract the semantic context ([Qwen3-VL-8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), `[9, 100, 4096]` per clip), with stride 16 for training and 17 (non-overlapping) for testing:

```bash
cd feature_extraction
python extract_semantic_context.py --input_root ../data/egoexo4d/exo_frames/train \
    --output_root ../data/egoexo4d/qwen_features/train --stride 16
python extract_semantic_context.py --input_root ../data/egoexo4d/exo_frames/test \
    --output_root ../data/egoexo4d/qwen_features/test --stride 17
cd ..
```

`extract_activity_attention.py` takes the same arguments and saves the prompt-to-video attention (`[9, 100]` per clip) used to locate interaction regions.

### Training and generation

```bash
python train.py --config configs/egoexo4d.yaml
torchrun --nproc_per_node=NUM_GPUS train.py --config configs/egoexo4d.yaml   # multi-GPU

python generate.py --config configs/egoexo4d.yaml --ckpt outputs/exoroute_egoexo4d/ckpt_latest.pth
```

## Citation

```bibtex
@article{wang2026exoroute,
  title   = {ExoRoute: Activity-Aware Exocentric Conditioning for Exocentric-to-Egocentric Video Generation},
  author  = {Wang, Xingyue and Hoe, Jiun Tian and Hu, Ping and Tan, Yap-Peng},
  journal = {arXiv preprint arXiv:2612.13049},
  year    = {2026}
}
```

## License

This project is released under the [Apache License 2.0](LICENSE). Files derived from Wan2.2 retain their original copyright notices.

## Acknowledgements

ExoRoute builds on [Wan2.2](https://github.com/Wan-Video/Wan2.2), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), and [DINOv3](https://github.com/facebookresearch/dinov3), and is evaluated on [Ego-Exo4D](https://ego-exo4d-data.org/) and [Assembly101](https://assembly-101.github.io/). We thank the authors for releasing their models and data.
