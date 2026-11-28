# Copyright © 2025 Apple Inc.

import os
import tempfile
import types
import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from mlx_lm.models import llama
from mlx_lm.tuner.trainer import (
    check_output_layer,
    chunked_loss,
    default_loss,
    evaluate,
    iterate_batches,
    loss_mask,
    loss_weights,
    raise_on_long_examples,
)
from mlx_lm.tuner.utils import linear_to_lora_layers


class MockDistributedGroup:
    def __init__(self, rank, size):
        self._rank = rank
        self._size = size

    def rank(self):
        return self._rank

    def size(self):
        return self._size


class TestTunerTrainer(unittest.TestCase):
    def test_iterate_batches_ddp(self):
        group = MockDistributedGroup(0, 1)

        def run(rank, size, batch):
            group._rank = rank
            group._size = size

            data = mx.arange(128).reshape(-1, 1).tolist()
            data = [(d, 0) for d in data]

            samples = set()
            for b, _ in iterate_batches(data, batch, 1, comm_group=group):
                samples.add(tuple(mx.flatten(b).tolist()))

            ref_batches = mx.arange(128).reshape(-1, batch).tolist()
            for b in ref_batches:
                self.assertTrue(tuple(b[rank::size]) in samples)

        run(0, 1, 4)
        run(0, 1, 8)
        run(0, 2, 8)
        run(1, 2, 8)
        run(0, 4, 8)
        run(1, 4, 8)
        run(2, 4, 8)
        run(3, 4, 8)

    def test_iterate_batches_seed(self):
        # One distinct token id per row so the batch order is observable.
        data = [([i + 1] * 8, 0) for i in range(64)]

        def order(seed, consume=0):
            np.random.seed(1)
            if consume:
                # Stand-in for anything else drawing from numpy in between.
                np.random.rand(consume)
            batches = iterate_batches(data, 4, 8, loop=True, seed=seed)
            return [b[0].tolist()[0] for b, _ in zip(batches, range(5))]

        # seed=0 must be honored like any other seed. It is also the default
        # in mlx_lm.lora's CONFIG_DEFAULTS, so `if seed:` silently dropped it.
        for seed in (0, 42):
            with self.subTest(seed=seed):
                self.assertEqual(order(seed), order(seed, consume=3))

        self.assertNotEqual(order(0), order(42))

    def _assert_backward(self, model):
        tokens = mx.array([[1, 2, 3, 4]], dtype=mx.int32)

        def loss_fn(current_model, inputs):
            return current_model(inputs).mean()

        loss, gradients = nn.value_and_grad(model, loss_fn)(model, tokens)
        mx.eval(loss, gradients)
        self.assertTrue(mx.isfinite(loss).item())

    def test_qwen3_moe_backward(self):
        from mlx_lm.models import qwen3_moe

        model = qwen3_moe.Model(
            qwen3_moe.ModelArgs(
                model_type="qwen3_moe",
                hidden_size=16,
                num_hidden_layers=1,
                intermediate_size=32,
                num_attention_heads=4,
                num_experts=4,
                num_experts_per_tok=2,
                decoder_sparse_step=1,
                mlp_only_layers=[],
                moe_intermediate_size=16,
                rms_norm_eps=1e-6,
                vocab_size=32,
                num_key_value_heads=2,
                head_dim=4,
                rope_theta=10_000.0,
                tie_word_embeddings=False,
                max_position_embeddings=128,
                norm_topk_prob=True,
            )
        )
        self._assert_backward(model)

    def test_granitemoe_backward(self):
        from mlx_lm.models import granitemoe

        model = granitemoe.Model(
            granitemoe.ModelArgs(
                model_type="granitemoe",
                hidden_size=16,
                num_hidden_layers=1,
                intermediate_size=32,
                num_attention_heads=4,
                rms_norm_eps=1e-6,
                vocab_size=32,
                logits_scaling=1.0,
                attention_multiplier=1.0,
                embedding_multiplier=1.0,
                residual_multiplier=1.0,
                max_position_embeddings=128,
                num_key_value_heads=2,
                attention_bias=False,
                rope_theta=10_000.0,
                num_local_experts=4,
                num_experts_per_tok=2,
            )
        )
        self._assert_backward(model)

    def test_granitemoehybrid_backward(self):
        from mlx_lm.models import granitemoehybrid

        model = granitemoehybrid.Model(
            granitemoehybrid.ModelArgs(
                model_type="granitemoehybrid",
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                max_position_embeddings=128,
                num_attention_heads=4,
                num_key_value_heads=2,
                attention_bias=False,
                embedding_multiplier=1.0,
                attention_multiplier=1.0,
                logits_scaling=1.0,
                residual_multiplier=1.0,
                layer_types=["attention"],
                rms_norm_eps=1e-6,
                rope_theta=10_000.0,
                num_local_experts=4,
                num_experts_per_tok=2,
                shared_intermediate_size=32,
            )
        )
        self._assert_backward(model)

    def test_lfm2_moe_backward(self):
        from mlx_lm.models import lfm2_moe

        model = lfm2_moe.Model(
            lfm2_moe.ModelArgs(
                model_type="lfm2_moe",
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                moe_intermediate_size=16,
                num_hidden_layers=2,
                num_experts=4,
                num_experts_per_tok=2,
                norm_topk_prob=True,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=128,
                use_expert_bias=False,
                num_dense_layers=1,
                norm_eps=1e-6,
                conv_bias=False,
                conv_L_cache=3,
                layer_types=["conv", "full_attention"],
            )
        )
        self._assert_backward(model)

    def test_switch_layers_backward(self):
        # indices.size >= 64 takes the sorted branch, which indexes with argsort output.
        from mlx_lm.layers.moe import SwitchGLU, SwitchMLP

        for cls in (SwitchGLU, SwitchMLP):
            with self.subTest(layer=cls.__name__):
                layer = cls(8, 16, 4)
                x = mx.random.normal((4, 9, 8))

                def loss_fn(x):
                    gates = x.sum(-1, keepdims=True) + mx.arange(4)
                    inds = mx.argpartition(-gates, kth=1, axis=-1)[..., :2]
                    return layer(x, inds).sum()

                mx.eval(mx.grad(loss_fn)(x))

    def test_group_expert_select_backward(self):
        # This gate reads scores back with take_along_axis, outside the switch layers.
        import importlib

        bias = mx.zeros((8,))
        for name in (
            "deepseek_v3",
            "deepseek_v32",
            "dots1",
            "exaone_moe",
            "glm4_moe",
            "glm4_moe_lite",
            "mimo_v2_flash",
            "nemotron_h",
        ):
            with self.subTest(model=name):
                module = importlib.import_module(f"mlx_lm.models.{name}.layers")
                select = module.group_expert_select

                def loss_fn(gates):
                    _, scores = select(gates, bias, 2, 2, 1, 1.0, True)
                    return scores.sum()

                mx.eval(mx.grad(loss_fn)(mx.random.normal((2, 3, 8))))

    def test_mistral4_expert_select_backward(self):
        from mlx_lm.models.mistral4.layers import mistral4_expert_select

        for n_group in (1, 2):
            with self.subTest(n_group=n_group):

                def loss_fn(gates):
                    _, scores = mistral4_expert_select(gates, 2, n_group, 1, 1.0, True)
                    return scores.sum()

                mx.eval(mx.grad(loss_fn)(mx.random.normal((4, 8))))

    def test_minimax_m3_vl_backward(self):
        from mlx_lm.models import minimax_m3_vl

        args = minimax_m3_vl.config.TextArgs(
            hidden_size=16,
            intermediate_size=8,
            shared_intermediate_size=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_local_experts=8,
            num_experts_per_tok=2,
            head_dim=4,
            rotary_dim=4,
            mlp_layer_types=["sparse"],
            layer_types=["minimax_m3_sparse"],
            index_n_heads=2,
            index_head_dim=4,
            index_block_size=2,
            index_topk_blocks=1,
            index_local_blocks=0,
        )
        layer = minimax_m3_vl.layers.DecoderLayer(args, 0)
        # Three key blocks exceed the top-1 budget and exercise sparse selection.
        inputs = mx.random.normal((1, 6, args.hidden_size))

        mx.eval(mx.grad(lambda x: layer(x).sum())(inputs))

    def test_gemma4_per_layer_inputs_backward(self):
        # With embeddings instead of token ids, the lookup gathers with argmin output.
        from mlx_lm.models import gemma4_text

        args = gemma4_text.ModelArgs.from_dict(
            {
                "model_type": "gemma4_text",
                "vocab_size": 32,
                "hidden_size": 8,
                "num_hidden_layers": 1,
                "intermediate_size": 16,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "num_global_key_value_heads": 1,
                "head_dim": 8,
                "global_head_dim": 8,
                "sliding_window": 8,
                "sliding_window_pattern": 1,
                "layer_types": ["full_attention"],
                "hidden_size_per_layer_input": 4,
                "num_kv_shared_layers": 0,
                "tie_word_embeddings": True,
            }
        )
        model = gemma4_text.Model(args).model
        embeddings = mx.random.normal((1, 3, args.hidden_size))

        def loss_fn(x):
            return model._get_per_layer_inputs(None, x).sum()

        mx.eval(mx.grad(loss_fn)(embeddings))


def tiny_llama(tie_word_embeddings=True, lora=True):
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=64,
        tie_word_embeddings=tie_word_embeddings,
    )
    mx.random.seed(0)
    model = llama.Model(args)
    if lora:
        model.freeze()
        linear_to_lora_layers(model, 2, {"rank": 4, "scale": 1.0, "dropout": 0.0})
        # LoRA's B starts at zero; give it values so every gradient is exercised.
        for layer in model.layers:
            for proj in (layer.self_attn.q_proj, layer.self_attn.v_proj):
                proj.lora_b = mx.random.normal(proj.lora_b.shape) * 0.1
    mx.eval(model.parameters())
    return model


def span_batch():
    """Two sequences with spans, as ChatDataset returns them with train_assistant_messages: all."""
    return [
        (list(range(1, 11)), [(2, 4), (7, 10)]),
        (list(range(20, 26)), [(3, 6)]),
    ]


class TestMaskedTraining(unittest.TestCase):
    def test_mask_marks_exactly_the_span_targets(self):
        data = [span_batch()[0]]
        batch, mask = next(iterate_batches(data, 1, 2048))
        self.assertEqual(mask.dtype, mx.bool_)
        self.assertEqual(mask.shape, (1, batch.shape[1] - 1))
        # Column c predicts the token at position c + 1.
        on = [c + 1 for c in range(mask.shape[1]) if mask[0, c].item()]
        self.assertEqual(on, [2, 3, 7, 8, 9])

    def test_batch_with_no_trained_tokens_raises(self):
        with self.assertRaises(ValueError):
            next(iterate_batches([(list(range(1, 11)), [])], 1, 2048))

    def test_long_example_raises_in_batches_when_truncation_is_off(self):
        with self.assertRaises(ValueError):
            next(iterate_batches([span_batch()[0]], 1, 5, truncate=False))

    def test_long_example_raises_before_training_when_truncation_is_off(self):
        with self.assertRaises(ValueError) as caught:
            raise_on_long_examples(span_batch(), 8)
        self.assertIn("10", str(caught.exception))
        raise_on_long_examples(span_batch(), 10)

    def test_default_loss_with_mask_equals_loss_on_masked_targets(self):
        model = tiny_llama(lora=False)
        batch, mask = next(iterate_batches(span_batch(), 2, 2048))
        loss, ntoks = default_loss(model, batch, mask)
        ce = nn.losses.cross_entropy(model(batch[:, :-1]), batch[:, 1:])
        expected = (ce * mask).sum() / mask.sum()
        self.assertEqual(ntoks.item(), 8)
        self.assertAlmostEqual(loss.item(), expected.item(), places=5)

    def check_chunked_matches(self, tie_word_embeddings):
        model = tiny_llama(tie_word_embeddings=tie_word_embeddings)
        batch, mask = next(iterate_batches(span_batch(), 2, 2048))
        full = nn.value_and_grad(model, default_loss)
        chunked = nn.value_and_grad(
            model, lambda m, b, l: chunked_loss(m, b, l, chunk_size=3)
        )
        (loss, ntoks), grads = full(model, batch, mask)
        (c_loss, c_ntoks), c_grads = chunked(model, batch, mask)
        self.assertEqual(ntoks.item(), c_ntoks.item())
        self.assertAlmostEqual(loss.item(), c_loss.item(), places=4)
        for (name, g), (_, c) in zip(tree_flatten(grads), tree_flatten(c_grads)):
            self.assertTrue(mx.allclose(g, c, atol=1e-4).item(), name)

    def test_chunked_loss_equals_unchunked_loss_with_tied_embeddings(self):
        self.check_chunked_matches(tie_word_embeddings=True)

    def test_chunked_loss_equals_unchunked_loss_with_an_output_layer(self):
        self.check_chunked_matches(tie_word_embeddings=False)

    def test_check_output_layer_raises_when_the_model_rescales_its_logits(self):
        model = tiny_llama(lora=False)
        check_output_layer(model)

        class Scaled(llama.Model):
            def __call__(self, inputs, *args, **kwargs):
                return super().__call__(inputs, *args, **kwargs) * 2.0

        scaled = Scaled(model.args)
        mx.eval(scaled.parameters())
        with self.assertRaises(ValueError):
            check_output_layer(scaled)

    def test_first_token_weight_of_one_gives_exactly_the_unweighted_loss(self):
        model = tiny_llama(lora=False)
        batch, mask = next(iterate_batches(span_batch(), 2, 2048))
        self.assertIs(loss_weights(mask), mask)
        ce = nn.losses.cross_entropy(model(batch[:, :-1]), batch[:, 1:]) * mask
        unweighted = ce.astype(mx.float32).sum() / mask.sum()
        for loss_fn in (
            default_loss,
            lambda m, b, l: default_loss(m, b, l, first_token_weight=1.0),
            lambda m, b, l: chunked_loss(m, b, l, chunk_size=3, first_token_weight=1),
        ):
            loss, ntoks = loss_fn(model, batch, mask)
            self.assertEqual(ntoks.item(), 8)
            self.assertAlmostEqual(loss.item(), unweighted.item(), places=6)
        loss, _ = default_loss(model, batch, mask, first_token_weight=1.0)
        self.assertEqual(loss.item(), unweighted.item())

    def test_first_token_weight_lands_only_on_each_spans_first_token(self):
        _, mask = next(iterate_batches(span_batch(), 2, 2048))
        weights = loss_weights(mask, 10.0)
        # Column c predicts the token at position c + 1. Batches are sorted by
        # length, so row 0 is the shorter sequence, with span (3, 6); row 1
        # has spans (2, 4) and (7, 10).
        rows = [
            {
                c + 1: weights[r, c].item()
                for c in range(weights.shape[1])
                if weights[r, c].item()
            }
            for r in range(2)
        ]
        self.assertEqual(rows[0], {3: 10.0, 4: 1.0, 5: 1.0})
        self.assertEqual(rows[1], {2: 10.0, 3: 1.0, 7: 10.0, 8: 1.0, 9: 1.0})

    def test_first_token_weight_lands_on_the_completions_first_token(self):
        weights = loss_weights(loss_mask(mx.array([[2, 5]]), 8), 10.0)
        self.assertEqual(weights[0].tolist(), [0, 10, 1, 1, 0, 0, 0, 0])

    def test_weighted_loss_is_the_weighted_mean_and_chunking_keeps_it(self):
        model = tiny_llama()
        batch, mask = next(iterate_batches(span_batch(), 2, 2048))
        weights = loss_weights(mask, 10.0)
        ce = nn.losses.cross_entropy(model(batch[:, :-1]), batch[:, 1:])
        expected = (ce * weights).sum() / weights.sum()
        full = nn.value_and_grad(
            model, lambda m, b, l: default_loss(m, b, l, first_token_weight=10.0)
        )
        chunked = nn.value_and_grad(
            model,
            lambda m, b, l: chunked_loss(
                m, b, l, chunk_size=3, first_token_weight=10.0
            ),
        )
        (loss, ntoks), grads = full(model, batch, mask)
        (c_loss, c_ntoks), c_grads = chunked(model, batch, mask)
        self.assertEqual(ntoks.item(), 8)
        self.assertEqual(c_ntoks.item(), 8)
        self.assertAlmostEqual(loss.item(), expected.item(), places=5)
        self.assertAlmostEqual(c_loss.item(), expected.item(), places=4)
        plain, _ = default_loss(model, batch, mask)
        self.assertNotAlmostEqual(loss.item(), plain.item(), places=3)
        for (name, g), (_, c) in zip(tree_flatten(grads), tree_flatten(c_grads)):
            self.assertTrue(mx.allclose(g, c, atol=1e-4).item(), name)

    def test_weighted_validation_loss_does_not_depend_on_batch_grouping(self):
        model = tiny_llama()
        # Four examples with different shares of first tokens among their
        # trained tokens, so a per-batch average weighted by token count
        # would differ from the weighted mean over the whole set.
        data = [
            (list(range(1, 13)), [(2, 3), (5, 6), (8, 9)]),
            (list(range(20, 32)), [(2, 11)]),
            (list(range(32, 42)), [(3, 5), (6, 9)]),
            (list(range(42, 50)), [(1, 7)]),
        ]
        for weight in (1.0, 10.0):
            loss = lambda m, b, l: default_loss(m, b, l, first_token_weight=weight)
            by_batch = {
                size: evaluate(
                    model, data, size, -1, loss=loss, first_token_weight=weight
                )
                for size in (1, 2, 4)
            }
            # One batch of all four is the weighted mean over the whole set.
            self.assertAlmostEqual(by_batch[1], by_batch[4], places=5, msg=weight)
            self.assertAlmostEqual(by_batch[2], by_batch[4], places=5, msg=weight)

    def test_offset_loss_excludes_padding_targets(self):
        model = tiny_llama(lora=False)
        tokens = [1, 2, 3, 4]
        unpadded = next(iterate_batches([(tokens, 2)], 1, len(tokens)))
        padded_offset = next(iterate_batches([(tokens, 2)], 1, 32))
        padded_span = next(iterate_batches([(tokens, [(2, 4)])], 1, 32))
        self.assertGreater(padded_offset[0].shape[1], len(tokens))

        expected_loss, _ = default_loss(model, *unpadded)
        for name, (batch, lengths) in (
            ("unpadded", unpadded),
            ("offset", padded_offset),
            ("span", padded_span),
        ):
            with self.subTest(name=name):
                targets = batch[:, 1:]
                mask = loss_mask(lengths, targets.shape[1]).tolist()[0]
                self.assertEqual(
                    [
                        token
                        for token, selected in zip(targets.tolist()[0], mask)
                        if selected
                    ],
                    [3, 4],
                )
                for loss, count in (
                    default_loss(model, batch, lengths),
                    chunked_loss(model, batch, lengths, chunk_size=3),
                ):
                    self.assertEqual(count.item(), 2)
                    self.assertAlmostEqual(loss.item(), expected_loss.item(), places=5)


class Processed(list):
    """Examples already tokenized, in the dataset shape train_model wraps in CacheDataset."""

    def process(self, d):
        return d


class TestLoraSettings(unittest.TestCase):
    def args(self, adapter_path, **overrides):
        from mlx_lm import lora

        settings = {**lora.CONFIG_DEFAULTS, "adapter_path": adapter_path, "iters": 1}
        settings.update(overrides)
        return types.SimpleNamespace(**settings)

    def test_train_model_refuses_long_examples_before_training(self):
        from mlx_lm import lora

        with tempfile.TemporaryDirectory() as tmp:
            args = self.args(
                tmp,
                batch_size=1,
                max_seq_length=5,
                truncate_long_sequences=False,
                num_layers=2,
            )
            with self.assertRaisesRegex(ValueError, "longer than max_seq_length"):
                lora.train_model(
                    args, tiny_llama(lora=False), Processed(span_batch()), Processed()
                )
            self.assertFalse(os.path.exists(os.path.join(tmp, "adapters.safetensors")))

    def test_train_model_trains_with_spans_and_chunked_loss(self):
        from mlx_lm import lora

        with tempfile.TemporaryDirectory() as tmp:
            args = self.args(
                tmp,
                batch_size=1,
                num_layers=2,
                loss_chunk_size=3,
                truncate_long_sequences=False,
                save_every=1,
            )
            lora.train_model(
                args, tiny_llama(lora=False), Processed(span_batch()), Processed()
            )
            self.assertTrue(os.path.exists(os.path.join(tmp, "adapters.safetensors")))

    def test_train_model_trains_with_a_first_token_weight(self):
        from mlx_lm import lora

        with tempfile.TemporaryDirectory() as tmp:
            args = self.args(
                tmp,
                batch_size=1,
                num_layers=2,
                loss_chunk_size=3,
                first_token_weight=10.0,
                save_every=1,
            )
            lora.train_model(
                args, tiny_llama(lora=False), Processed(span_batch()), Processed()
            )
            self.assertTrue(os.path.exists(os.path.join(tmp, "adapters.safetensors")))

    def test_train_model_refuses_a_first_token_weight_that_isnt_positive(self):
        from mlx_lm import lora

        with tempfile.TemporaryDirectory() as tmp:
            args = self.args(tmp, batch_size=1, num_layers=2, first_token_weight=0)
            with self.assertRaisesRegex(ValueError, "first_token_weight"):
                lora.train_model(
                    args, tiny_llama(lora=False), Processed(span_batch()), Processed()
                )

    def test_train_model_with_chunked_loss_checks_the_output_layer(self):
        from mlx_lm import lora

        class Scaled(llama.Model):
            def __call__(self, inputs, *args, **kwargs):
                return super().__call__(inputs, *args, **kwargs) * 2.0

        model = Scaled(tiny_llama(lora=False).args)
        with tempfile.TemporaryDirectory() as tmp:
            args = self.args(tmp, batch_size=1, num_layers=2, loss_chunk_size=3)
            with self.assertRaisesRegex(ValueError, "changes its logits"):
                lora.train_model(args, model, Processed(span_batch()), Processed())


if __name__ == "__main__":
    unittest.main()
