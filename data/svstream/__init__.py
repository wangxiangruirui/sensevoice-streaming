"""Streaming SenseVoice acosutic frontend: data, blocking, features, targets.

Agent A deliverable. Stable public API:

    from svstream.manifest import (
        TRAIN_SUBSETS, DEV_SUBSETS, TEST_SUBSETS, SPLITS,
        Utterance, Word, load_split, iter_split, iter_all, split_counts,
    )
    from svstream.blocks import (
        BLOCK_MS_CHOICES, EVAL_BLOCK_MS, choose_block_ms,
        Block, BlockPlan, plan_blocks, word_end_sample,
    )
    from svstream.features import (
        FEATURE_CONF, FRAME_LEN, FRAME_SHIFT, LFR_M, LFR_N,
        FeatureState, StreamingFeatureExtractor,
        whole_sentence_features, load_cmvn,
    )
    from svstream.targets import (
        TargetTokens, tokenize_utterance, load_tokenizer,
    )
"""

__all__ = [
    "manifest",
    "blocks",
    "features",
    "targets",
]

__version__ = "1.0.0"
