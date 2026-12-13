import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import yaml
from diffusers import AutoencoderDC, SanaTransformer2DModel
from PIL import Image

from sana_vton.dataset import FullBatchSampler, TryOnDataset, collate_flow_batch
from sana_vton.model import LoRALinear, SanaVTON, add_attention_lora
from sana_vton.train import flow_loss


def tiny_transformer():
    return SanaTransformer2DModel(
        in_channels=4, out_channels=4, sample_size=4,
        num_attention_heads=2, attention_head_dim=8, num_layers=1,
        caption_channels=16, num_cross_attention_heads=2,
        cross_attention_head_dim=8, cross_attention_dim=16,
    )


class PipelineTest(unittest.TestCase):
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
            self.assertIn("Encoded 3 unique images for 1 examples in", training.stdout)
            self.assertIn("Noise workers: 1. Prefetch: 2.", training.stdout)
            self.assertIn("Latent per stream: (4, 4, 1, 2)", training.stdout)
            self.assertNotIn("Training:", training.stderr)
            with Image.open(root / "loss.png") as plot:
                plot.verify()
            saved = torch.load(root / "latest.pt", weights_only=True)
            self.assertEqual(saved["step"], 1)
            expected_keys = {"stream_embedding"}
            for projection in ("to_q", "to_k", "to_v", "to_out.0"):
                for direction in ("down", "up"):
                    expected_keys.add(f"blocks.0.attn1.{projection}.lora_{direction}.weight")
            self.assertEqual(set(saved["weights"]), expected_keys)
            self.assertGreater(saved["weights"]["blocks.0.attn1.to_v.lora_up.weight"].abs().max().item(), 0)
            continued = root / "continued"
            continuation = subprocess.run(
                [sys.executable, "-m", "sana_vton.train", "--init-from", str(root / "latest.pt"),
                 "--manifest", str(manifest), "--output", str(continued), "--max-steps", "1", "--device", "cpu"],
                check=True, capture_output=True, text=True,
            )
            self.assertIn("step 2/2 loss=", continuation.stdout)
            with Image.open(continued / "loss.png") as plot:
                plot.verify()
            updated = torch.load(continued / "latest.pt", weights_only=True)
            self.assertEqual(updated["step"], 2)
            torch.testing.assert_close(updated["weights"]["stream_embedding"], saved["weights"]["stream_embedding"])
            adapter = "blocks.0.attn1.to_v.lora_up.weight"
            self.assertFalse(torch.equal(updated["weights"][adapter], saved["weights"][adapter]))
            result = root / "tryon.png"
            subprocess.run(
                [sys.executable, "-m", "sana_vton.inference", "--checkpoint", str(continued / "latest.pt"),
                 "--person", str(root / "person.png"), "--garment", str(root / "garment.png"),
                 "--output", str(result), "--steps", "3", "--device", "cpu"],
                check=True,
            )
            with Image.open(result) as image:
                self.assertEqual(image.size, (64, 32))
