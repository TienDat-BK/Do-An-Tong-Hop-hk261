import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml
from diffusers import AutoencoderDC, SanaTransformer2DModel
from PIL import Image

from sana_vton.dataset import FullBatchSampler, TryOnDataset, collate_flow_batch
from sana_vton.latent_cache import CACHE_VERSION, image_sizes_json, load_latent_cache, manifest_sha256
from sana_vton.model import (
    LoRADepthwiseConv,
    LoRALinear,
    SanaVTON,
    add_attention_lora,
    add_denoiser_projection_lora,
    linear_attention_with_garment_share,
    set_trainable_attention,
)
from sana_vton.runtime import restore_training_weights
from sana_vton.train import flow_loss


def tiny_transformer():
    return SanaTransformer2DModel(
        in_channels=4, out_channels=4, sample_size=4,
        num_attention_heads=2, attention_head_dim=8, num_layers=1,
        caption_channels=16, num_cross_attention_heads=2,
        cross_attention_head_dim=8, cross_attention_dim=16,
    )


class PipelineTest(unittest.TestCase):
    def test_cached_latents_keep_layout_and_flag_empty_edit_masks(self):
        config = {"vae_model": "test-vae", "image_sizes": {
            "noisy": {"height": 64, "width": 32}, "person": {"height": 64, "width": 32},
            "garment": {"height": 32, "width": 32},
        }}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "train.csv"
            manifest.write_text("person,garment,target\np.png,g.png,t.png\np2.png,g2.png,t2.png\n")
            cache_path = root / "cache.h5"
            with h5py.File(cache_path, "w") as cache:
                cache.attrs.update(format_version=CACHE_VERSION, vae_model=config["vae_model"],
                                   manifest_sha256=manifest_sha256(manifest), image_sizes=image_sizes_json(config),
                                   num_examples=2, spatial_compression_ratio=32, latent_channels=4)
                cache["person"] = np.ones((2, 4, 2, 1), dtype=np.float32)
                cache["garment"] = np.ones((2, 4, 1, 1), dtype=np.float32)
                cache["target"] = np.ones((2, 4, 2, 1), dtype=np.float32)
                cache["edit_mask"] = np.array([0.0, 0.5, 0.0, 0.0], dtype=np.float32).reshape(2, 1, 2, 1)
            cached = load_latent_cache(cache_path, config, manifest=manifest, require_edit_mask=True)
            batch = collate_flow_batch([cached[0], cached[1]], 1000, 4.0)
            self.assertEqual(batch["garment"].shape, (2, 4, 1, 1))
            self.assertEqual(batch["edit_mask_valid"].tolist(), [True, False])
            self.assertEqual(len(load_latent_cache(cache_path, config, limit=1)), 1)
            manifest.write_text("person,garment,target\np2.png,g2.png,t2.png\n")
            with self.assertRaisesRegex(ValueError, "manifest does not match"):
                load_latent_cache(cache_path, config, manifest=manifest)

    def test_full_batches_repeat_examples_with_independent_noise(self):
        sampler = FullBatchSampler(2, 4, 2, torch.Generator().manual_seed(7))
        batches = list(sampler)
        self.assertEqual([sorted(batch) for batch in batches], [[0, 0, 1, 1]] * 2)
        examples = [
            {"person": torch.full((4, 2, 3), float(index)), "garment": torch.zeros(4, 2, 3),
             "target": torch.ones(4, 2, 3)}
            for index in batches[0]
        ]
        torch.manual_seed(7)
        noisy = collate_flow_batch(examples, num_timesteps=1000, flow_shift=3.0)
        self.assertEqual(tuple(noisy["noisy"].shape), (4, 4, 2, 3))
        self.assertEqual(tuple(noisy["timestep"].shape), (4,))
        self.assertFalse(torch.equal(noisy["flow_target"][0], noisy["flow_target"][2]))
        self.assertEqual(noisy["person"][:, 0, 0, 0].tolist(), [float(i) for i in batches[0]])
        uneven = list(FullBatchSampler(3, 4, 3, torch.Generator().manual_seed(7)))
        self.assertEqual([len(batch) for batch in uneven], [4, 4, 4])
        self.assertEqual(sorted(sum(uneven, [])), [0] * 4 + [1] * 4 + [2] * 4)

    def test_fp16_projection_keeps_fp32_adapter_gradients(self):
        base = torch.nn.Linear(8, 16, dtype=torch.float16).requires_grad_(False)
        adapter = LoRALinear(base, rank=2, alpha=2)
        inputs = torch.randn(2, 8, dtype=torch.float16)
        result = adapter(inputs)
        self.assertEqual(result.dtype, torch.float16)
        torch.testing.assert_close(result, base(inputs), rtol=0, atol=0)
        result.float().square().mean().backward()
        self.assertEqual(adapter.lora_up.weight.grad.dtype, torch.float32)
        self.assertIsNone(base.weight.grad)

    def test_attention_lora_initially_preserves_output_and_freezes_backbone(self):
        torch.manual_seed(11)
        model = SanaVTON(tiny_transformer())
        noisy, person, garment = [torch.randn(1, 4, 3, 4) for _ in range(3)]
        timestep = torch.tensor([500])
        with torch.no_grad():
            expected = model(noisy, timestep, person, garment)
        add_attention_lora(model, rank=2, alpha=2)
        model.gradient_checkpointing = True
        prediction = model(noisy, timestep, person, garment)
        torch.testing.assert_close(prediction, expected, rtol=0, atol=0)
        prediction.square().mean().backward()

        trained = {name for name, param in model.named_parameters() if param.requires_grad}
        self.assertEqual(len(trained), 8)
        for name, param in model.named_parameters():
            if name in trained:
                self.assertIn(".attn1.", name)
                self.assertIsNotNone(param.grad)
            else:
                self.assertIsNone(param.grad, name)

    def test_denoiser_lora_preserves_output_at_init_and_trains_projections(self):
        torch.manual_seed(11)
        model = SanaVTON(tiny_transformer())
        projection_names = {name for name, layer in model.named_modules() if isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d))}
        add_attention_lora(model, rank=2, alpha=2)
        existing_adapter = model.blocks[0].attn1.to_q.lora_up.weight
        noisy, person, garment = [torch.randn(1, 4, 3, 4) for _ in range(3)]
        inputs = (noisy, torch.tensor([500]), person, garment)
        with torch.no_grad():
            existing_adapter.normal_(std=0.1)
            expected = model(*inputs)

        add_denoiser_projection_lora(model, rank=2, alpha=2)
        self.assertIs(model.blocks[0].attn1.to_q.lora_up.weight, existing_adapter)
        adapter_names = {
            name.removesuffix(".lora_up.weight")
            for name, _ in model.named_parameters() if name.endswith(".lora_up.weight")
        }
        self.assertEqual(adapter_names, projection_names)
        prediction = model(*inputs)
        torch.testing.assert_close(prediction, expected, rtol=0, atol=0)
        prediction.square().mean().backward()

        for projection in (model.patch_embed.proj, model.time_embed.linear, model.blocks[0].ff.conv_inverted,
                           model.blocks[0].ff.conv_depth, model.blocks[0].ff.conv_point, model.proj_out):
            self.assertIsNone(projection.base.weight.grad)
            self.assertGreater(projection.lora_up.weight.grad.abs().sum().item(), 0)

    def test_depthwise_lora_merges_its_rank_one_factors_per_channel(self):
        torch.manual_seed(15)
        base = torch.nn.Conv2d(4, 4, 3, stride=2, padding=1, groups=4).requires_grad_(False)
        adapter = LoRADepthwiseConv(base, scale=0.5)
        inputs = torch.randn(2, 4, 9, 9)
        torch.testing.assert_close(adapter(inputs), base(inputs), rtol=0, atol=0)

        with torch.no_grad():
            adapter.lora_up.weight.normal_(std=0.1)
        branch = torch.nn.functional.conv2d(inputs, adapter.lora_down.weight, stride=2, padding=1, groups=4)
        expected = base(inputs) + 0.5 * adapter.lora_up(branch)
        prediction = adapter(inputs)
        torch.testing.assert_close(prediction, expected)
        prediction.square().mean().backward()
        self.assertIsNone(base.weight.grad)
        self.assertIsNotNone(adapter.lora_down.weight.grad)
        self.assertIsNotNone(adapter.lora_up.weight.grad)

    def test_full_attention_merges_lora_and_freezes_other_parameters(self):
        torch.manual_seed(14)
        model = SanaVTON(tiny_transformer())
        add_attention_lora(model, rank=2, alpha=2)
        inputs = (torch.randn(1, 4, 3, 4), torch.tensor([500]), torch.randn(1, 4, 3, 4), torch.randn(1, 4, 2, 2))
        with torch.no_grad():
            model.blocks[0].attn1.to_q.lora_up.weight.normal_(std=0.05)
            expected = model(*inputs)

        set_trainable_attention(model)
        prediction = model(*inputs)
        torch.testing.assert_close(prediction, expected, rtol=1e-5, atol=1e-6)
        prediction.square().mean().backward()
        trained = {}
        for name, param in model.named_parameters():
            if ".attn1." in name:
                self.assertTrue(param.requires_grad)
                self.assertIsNotNone(param.grad)
                trained[name] = param.detach()
            else:
                self.assertFalse(param.requires_grad)
                self.assertIsNone(param.grad)
        self.assertFalse(any("lora" in name for name in trained))
        with self.assertRaisesRegex(ValueError, "every trainable attention weight"):
            restore_training_weights(model, {"stream_embedding": model.stream_embedding.detach()})
        restore_training_weights(model, {**trained, "stream_embedding": model.stream_embedding.detach()})

    def test_garment_attention_share_matches_dense_reference(self):
        torch.manual_seed(13)
        model = SanaVTON(tiny_transformer())
        add_attention_lora(model, rank=2, alpha=2)
        attention = model.blocks[0].attn1
        tokens = torch.randn(2, 18, 16)
        output, garment_share = linear_attention_with_garment_share(attention, tokens, noisy_tokens=6, garment_tokens=4)
        torch.testing.assert_close(output, attention(tokens), rtol=0, atol=0)

        def heads(projection):
            return projection(tokens).reshape(2, 18, 2, 8).transpose(1, 2).relu()

        scores = heads(attention.to_q)[:, :, :6] @ heads(attention.to_k).transpose(-1, -2)
        reference = scores[..., -4:].sum(-1) / (scores.sum(-1) + 1e-15)
        self.assertEqual(garment_share.shape, (2, 2, 6))
        torch.testing.assert_close(garment_share, reference)
        garment_share.mean().backward()
        self.assertGreater(attention.to_q.lora_up.weight.grad.abs().max().item(), 0)
        self.assertGreater(attention.to_k.lora_up.weight.grad.abs().max().item(), 0)
        value_grad = attention.to_v.lora_up.weight.grad
        if value_grad is not None:
            self.assertEqual(value_grad.count_nonzero().item(), 0)

    def test_joint_attention_separate_mix_ffn_and_backward(self):
        torch.manual_seed(7)
        model = SanaVTON(tiny_transformer())
        self.assertFalse(any("attn2" in name or "caption" in name for name, _ in model.named_parameters()))
        inputs = [torch.randn(2, 4, 3, 4) for _ in range(3)]
        timestep = torch.tensor([100, 600])
        shapes = {}
        attn_hook = model.blocks[0].attn1.register_forward_pre_hook(
            lambda _, args: shapes.update(attention=args[0].shape)
        )
        ff_hook = model.blocks[0].ff.register_forward_pre_hook(
            lambda _, args: shapes.update(ffn=args[0].shape)
        )
        prediction = model(inputs[0], timestep, inputs[1], inputs[2])
        attn_hook.remove()
        ff_hook.remove()

        self.assertEqual(shapes["attention"], (2, 36, 16))
        self.assertEqual(shapes["ffn"], (6, 16, 3, 4))
        self.assertEqual(prediction.shape, inputs[0].shape)
        changed = model(inputs[0], timestep, inputs[1], inputs[2].flip(-1) + 1)
        self.assertFalse(torch.allclose(prediction, changed))
        model.gradient_checkpointing = True
        batch = collate_flow_batch(
            [dict(target=target, person=person, garment=garment) for target, person, garment in zip(*inputs)],
            num_timesteps=1000, flow_shift=3.0,
        )
        loss = flow_loss(model, batch)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(model.stream_embedding.grad).all())
        self.assertTrue((model.stream_embedding.grad.abs().sum(dim=1) > 0).all())

    def test_mixed_grids_share_attention_but_batch_mix_ffn_by_shape(self):
        model = SanaVTON(tiny_transformer())
        noisy = torch.randn(2, 4, 3, 4)
        person = torch.randn_like(noisy)
        garment = torch.randn(2, 4, 2, 2)
        sequence_shapes = []
        ffn_shapes = []
        attn_hook = model.blocks[0].attn1.register_forward_pre_hook(
            lambda _, args: sequence_shapes.append(args[0].shape)
        )
        ff_hook = model.blocks[0].ff.register_forward_pre_hook(lambda _, args: ffn_shapes.append(args[0].shape))
        timestep = torch.tensor([100, 600])
        velocity = model(noisy, timestep, person, garment)
        attn_hook.remove()
        ff_hook.remove()
        self.assertEqual(sequence_shapes, [(2, 28, 16)])
        self.assertEqual(ffn_shapes, [(4, 16, 3, 4), (2, 16, 2, 2)])
        self.assertEqual(velocity.shape, noisy.shape)

        captured = {0: None}
        observed = model(noisy, timestep, person, garment, garment_attention_maps=captured)
        _, training_share = model(noisy, timestep, person, garment, training_attention_loss=True)
        torch.testing.assert_close(observed, velocity, rtol=0, atol=0)
        torch.testing.assert_close(captured[0], training_share, rtol=0, atol=0)

    def test_train_and_infer_cli_offline(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tiny_transformer().half().save_pretrained(root / "base" / "transformer", variant="fp16")
            vae = AutoencoderDC(
                latent_channels=4,
                encoder_block_out_channels=(8, 8, 8, 8, 8, 8),
                decoder_block_out_channels=(8, 8, 8, 8, 8, 8),
                encoder_layers_per_block=(1, 1, 1, 1, 1, 1),
                decoder_layers_per_block=(1, 1, 1, 1, 1, 1),
            )
            vae.save_pretrained(root / "vae")

            for name, color in (("person", "orange"), ("garment", "blue"), ("target", "gray")):
                Image.new("RGB", (36, 24), color).save(root / f"{name}.png")
            manifest = root / "pairs.csv"
            manifest.write_text("person,garment,target\nperson.png,garment.png,target.png\n")
            self.assertEqual(TryOnDataset(manifest, 32, 64)[0]["person"].shape, (3, 32, 64))

            config = yaml.safe_load(Path("sana_vton/configs/sana_600m_512_vton.yaml").read_text())
            config.pop("image_sizes")
            config.update(
                base_model=str(root / "base"), vae_model=str(root / "vae"), height=32, width=64, num_workers=1
            )
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(config))
            training = subprocess.run(
                [sys.executable, "-m", "sana_vton.train", "--config", str(config_path),
                 "--manifest", str(manifest), "--output", str(root), "--max-steps", "1", "--device", "cpu",
                 "--batch-size", "4"],
                check=True, capture_output=True, text=True,
            )
            self.assertIn("step 1/1 loss=", training.stdout)
            self.assertIn("Encoded 3 unique image/size pairs for 1 examples in", training.stdout)
            self.assertIn("Noise workers: 1. Prefetch: 2.", training.stdout)
            self.assertIn("Latents: noisy (4, 4, 1, 2), person (4, 4, 1, 2), garment (4, 4, 1, 2)", training.stdout)
            self.assertNotIn("Training:", training.stderr)
            self.assertEqual({path.name for path in root.glob("*loss.png")}, {"loss.png"})
            with Image.open(root / "loss.png") as plot:
                plot.verify()
            saved = torch.load(root / "latest.pt", weights_only=True)
            self.assertEqual(saved["step"], 1)
            only_loss, = saved["loss_history"]
            self.assertEqual(only_loss["step"], 1)
            self.assertEqual(only_loss["loss"], only_loss["flow_loss"])
            self.assertIsNone(only_loss["attention_loss"])
            with (root / "loss_history.csv").open(newline="") as stream:
                only_row, = csv.DictReader(stream)
            self.assertEqual(only_row["attention_loss"], "")
            self.assertEqual(saved["config"]["image_sizes"], dict.fromkeys(
                ("noisy", "person", "garment"), {"height": 32, "width": 64}
            ))
            expected_keys = {"stream_embedding"}
            for projection in ("to_q", "to_k", "to_v", "to_out.0"):
                for direction in ("down", "up"):
                    expected_keys.add(f"blocks.0.attn1.{projection}.lora_{direction}.weight")
            self.assertEqual(set(saved["weights"]), expected_keys)
            self.assertGreater(saved["weights"]["blocks.0.attn1.to_v.lora_up.weight"].abs().max().item(), 0)
            continued = root / "continued"
            edit_mask = Image.new("L", (36, 24), 0)
            edit_mask.paste(255, (0, 0, 18, 24))
            edit_mask.save(root / "edit.png")
            masked_manifest = root / "masked_pairs.csv"
            masked_manifest.write_text("person,garment,target,edit_mask\nperson.png,person.png,target.png,edit.png\n")
            legacy_checkpoint = root / "legacy.pt"
            legacy_config = {**saved["config"], "height": 32, "width": 64}
            legacy_config.pop("image_sizes")
            torch.save({"weights": saved["weights"], "config": legacy_config, "step": saved["step"]}, legacy_checkpoint)
            continuation = subprocess.run(
                [sys.executable, "-m", "sana_vton.train", "--init-from", str(legacy_checkpoint),
                 "--manifest", str(masked_manifest), "--output", str(continued), "--max-steps", "1", "--device", "cpu",
                 "--noisy-size", "32x64", "--garment-size", "32x32",
                 "--attention-loss", "--attention-loss-weight", "0.25"],
                check=True, capture_output=True, text=True,
            )
            self.assertIn("step 2/2 loss=", continuation.stdout)
            self.assertIn("Checkpoint has no loss history. Recording loss from step 2.", continuation.stdout)
            self.assertIn("Encoded 3 unique image/size pairs for 1 examples in", continuation.stdout)
            self.assertIn("Latents: noisy (4, 4, 2, 1), person (4, 4, 1, 2), garment (4, 4, 1, 1)", continuation.stdout)
            self.assertIn("Joint tokens per sample: 5", continuation.stdout)
            self.assertRegex(continuation.stdout, r"attention_loss=0\.[0-9]{5}")
            expected_plots = {"loss.png", "flow_loss.png", "attention_loss.png"}
            self.assertEqual({path.name for path in continued.glob("*loss.png")}, expected_plots)
            for filename in expected_plots:
                with Image.open(continued / filename) as plot:
                    plot.verify()
            updated = torch.load(continued / "latest.pt", weights_only=True)
            self.assertEqual(updated["step"], 2)
            previous_loss, = updated["loss_history"]
            self.assertEqual(previous_loss["step"], 2)
            self.assertEqual(previous_loss["attention_loss_weight"], 0.25)
            self.assertEqual(updated["config"]["image_sizes"], {
                "noisy": {"height": 64, "width": 32},
                "person": {"height": 32, "width": 64},
                "garment": {"height": 32, "width": 32},
            })
            self.assertTrue(updated["config"]["training_attention_loss"])
            self.assertEqual(updated["config"]["attention_loss_weight"], 0.25)
            torch.testing.assert_close(updated["weights"]["stream_embedding"], saved["weights"]["stream_embedding"])
            adapter = "blocks.0.attn1.to_v.lora_up.weight"
            self.assertFalse(torch.equal(updated["weights"][adapter], saved["weights"][adapter]))

            resumed = subprocess.run(
                [sys.executable, "-m", "sana_vton.train", "--init-from", str(continued / "latest.pt"),
                 "--manifest", str(masked_manifest), "--output", str(continued), "--max-steps", "2", "--device", "cpu",
                 "--attention-loss-weight", "0.5"],
                check=True, capture_output=True, text=True,
            )
            self.assertIn("Loaded loss history through step 2.", resumed.stdout)
            final = torch.load(continued / "latest.pt", weights_only=True)
            self.assertEqual(final["step"], 4)
            self.assertEqual(final["loss_history"][0], previous_loss)
            with (continued / "loss_history.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(row["step"]) for row in rows], [2, 3, 4])
            self.assertEqual([float(row["attention_loss_weight"]) for row in rows], [0.25, 0.5, 0.5])
            for row, stored in zip(rows, final["loss_history"], strict=True):
                for field in ("loss", "flow_loss", "attention_loss"):
                    self.assertEqual(float(row[field]), stored[field])
            for filename in expected_plots:
                with Image.open(continued / filename) as plot:
                    plot.verify()

            result = root / "tryon.png"
            subprocess.run(
                [sys.executable, "-m", "sana_vton.inference", "--checkpoint", str(continued / "latest.pt"),
                 "--person", str(root / "person.png"), "--garment", str(root / "garment.png"),
                 "--output", str(result), "--steps", "3", "--device", "cpu"],
                check=True,
            )
            with Image.open(result) as image:
                self.assertEqual(image.size, (32, 64))
