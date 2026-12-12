import inspect

import sentencepiece as spm
from funasr.tokenizer.sentencepiece_tokenizer import SentencepiecesTokenizer

BPE = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/models/SenseVoiceSmall/chn_jpn_yue_eng_ko_spectok.bpe.model"
print("init sig:", inspect.signature(SentencepiecesTokenizer.__init__))
print("decode sig:", inspect.signature(SentencepiecesTokenizer.decode))
tok = SentencepiecesTokenizer(bpemodel=BPE, split_with_space=True)
sp = spm.SentencePieceProcessor()
sp.load(BPE)
ids = [1792, 111, 472, 3099, 1395, 6, 1521, 1077, 4, 12, 18, 133, 7251, 5, 785, 250, 4625, 568, 94, 734, 661, 232]
print("funasr :", repr(tok.decode(ids)))
print("spm    :", repr(sp.decode(ids)))
# also with a leading non-space piece
ids2 = [94, 1050, 233, 2345]
print("funasr2:", repr(tok.decode(ids2)))
print("spm2   :", repr(sp.decode(ids2)))
