"""Deterministic HDF5 sampling with the author's prompt, collator and image augmentation."""
import json
import random

import numpy as np


def frame_indices(manifest, split):
    assert split == 'train'
    return [(str(i),j) for i,n in enumerate(manifest['lengths']) for j in range(n-7)]


def read_frame(stream,demo_id,t):
    g=stream[demo_id]
    return dict(image=g['full_image'][t],wrist_image=g['wrist_image'][t],
                proprio=g['state'][t],actions=g['actions'][t:t+8])


def normalize(values, stats):
    low, high = (np.asarray(stats[k], dtype=np.float32) for k in ('q01', 'q99'))
    result = np.where(stats.get('mask', True), np.clip(2 * (values - low) / (high - low + 1e-8) - 1, -1, 1), values)
    constant = (np.asarray(stats['max']) == np.asarray(stats['min'])) & np.asarray(stats.get('mask',True))
    return np.where(constant, 0, result).astype(np.float32)


class TrainInput:
    def __init__(self, stream, manifest, stats, processor, seed):
        import tensorflow as tf
        import dlimp as dl
        from prismatic.models.backbones.llm.prompting import QwenPromptBuilder
        from prismatic.util.data_utils import PaddedCollatorForActionPrediction
        from prismatic.vla.action_tokenizer import ActionTokenizer
        from prismatic.vla.datasets import RLDSBatchTransform

        self.stream, self.manifest, self.stats, self.seed = stream, manifest, stats, seed
        self.frames = frame_indices(manifest, 'train')
        self.transform = RLDSBatchTransform(ActionTokenizer(processor.tokenizer), processor.tokenizer,
                                           processor.image_processor.apply_transform, QwenPromptBuilder,
                                           use_wrist_image=True, use_minivlm=True)
        self.collate = PaddedCollatorForActionPrediction(processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id)
        # The author's resize, stateless augmentations, parameter ranges and operation order.
        @tf.function(input_signature=[tf.TensorSpec((None, None, 3), tf.uint8), tf.TensorSpec((2,), tf.int32)])
        def augment(image, seed):
            image = tf.io.decode_jpeg(tf.io.encode_jpeg(image), channels=3)
            image = dl.transforms.resize_image(image, size=(224, 224))
            return dl.transforms.augment_image(image, seed=seed, random_resized_crop=dict(scale=[.9, .9], ratio=[1., 1.]),
                      random_brightness=[.2], random_contrast=[.8, 1.2], random_saturation=[.8, 1.2], random_hue=[.05],
                      augment_order=['random_resized_crop', 'random_brightness', 'random_contrast', 'random_saturation', 'random_hue'])
        self.augment = augment

    def batch(self, step, microbatch):
        # A sampler keyed only by task seed and optimizer position gives both treatments identical examples.
        rng = np.random.default_rng([self.seed, step, microbatch])
        examples = []
        for index in rng.integers(len(self.frames), size=8):
            frame = read_frame(self.stream, *self.frames[index])
            obs = {'proprio': normalize(frame['proprio'], self.stats['proprio'])[None]}
            seed = rng.integers(0, 2**31 - 2, size=2, dtype=np.int32)
            for i, (src, dst) in enumerate((('image', 'image_primary'), ('wrist_image', 'image_wrist'))):
                obs[dst] = self.augment(frame[src], seed + i).numpy()[None]
            # Author Qwen token-padding uses random.choices. Seed it independently of model initialization.
            random.seed(int(rng.integers(2**32)))
            examples.append(self.transform(dict(dataset_name=self.manifest['name'], observation=obs,
                            task={'language_instruction': self.manifest['prompt'].encode()},
                            action=normalize(frame['actions'], self.stats['action']))))
        return self.collate(examples)


