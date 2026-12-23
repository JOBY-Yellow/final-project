import json
import math
from pathlib import Path
import numpy as np
from preprocess_image import PreprocessImage
from preprocess_text import PreprocessText
from image_encoder import ImageEncoder
from text_encoder import TextEncoder


class CLIP:
    def __init__(self, path=None):
        """Provided: Load only the fine-tuned OpenCLIP parameters and original BPE."""
        if path is None:
            path = Path(__file__).resolve().parent / 'openclip.npz'
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata']))
            merges = data['bpe_merges'].tolist()
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]
        self.preprocess_image = PreprocessImage()
        self.preprocess_text = PreprocessText(merges)
        self.image_encoder = ImageEncoder(self.weights)
        self.text_encoder = TextEncoder(self.weights)

    def encode_image(self, path):
        return self.image_encoder(self.preprocess_image(path))

    def encode_text(self, text):
        return self.text_encoder(self.preprocess_text(text))

    def similarity(self, images, texts):
        """TODO-08: Compare normalized image/text vectors; return [N,M]."""
        # 两个编码器已将向量归一化，点积就是余弦相似度。
        # 结果 S[i, j] 比较第 i 张图与第 j 条文本。图搜文取 S[i, :]，文搜图取 S[:, j]。
        # Step 1: Transpose text vectors; [M,512] -> [512,M]. (provided)
        transposed = texts.T

        # Step 2: Multiply images [N,512] by texts [512,M] to obtain cosine scores. [TODO-08]
        return images @ transposed

    def contrastive_loss(self, images, texts):
        """TODO-09: Average image-to-text/text-to-image cross-entropy for B pairs."""
        # Step 1: Compute paired-batch cosine similarities; [B,B]. [TODO-09]
        cosine = self.similarity(images, texts)

        # Step 2: Exponentiate the learned inverse-temperature parameter. (provided)
        scale = np.exp(self.weights['logit_scale'])

        # Step 3: Multiply cosine scores by this scale to obtain logits; [B,B]. [TODO-09]
        # 正的缩放系数不改变检索排名，但会改变 softmax 分布，进而影响交叉熵。
        logits = cosine * scale

        # Step 4: Process both retrieval directions (loop scaffold provided).
        # For either direction, row i's correct candidate is column i.
        # 图文按相同顺序配对，正确答案都在对角线上。转置后每行的查询从图片变成了文本。
        losses = []
        for direction in (logits, logits.T):
            # Step 5: Subtract each row's maximum for numerical stability. (provided)
            row_max = direction.max(axis=1, keepdims=True)
            shifted = direction - row_max

            # Step 6: Exponentiate, then sum over candidates in each row; [B]. [TODO-09]
            sums = np.exp(shifted).sum(axis=1)

            # Step 7: Use standard-library log(sum) minus the correct-pair logit. [TODO-09]
            # -log(p_correct) = log(sum(exp(shifted))) - shifted[i,i].
            # 直接在对数形式下计算，可避免先求出极小概率再取对数时出现 log(0)。
            row_losses = []
            for i in range(len(sums)):
                row_losses.append(math.log(sums[i]) - float(shifted[i, i]))

            # Step 8: Average row losses for this retrieval direction. [TODO-09]
            losses.append(sum(row_losses) / len(row_losses))

        # Step 9: Average the two directions and return a Python scalar. [TODO-09]
        # 一张图可能和多条文本相似，反向检索时竞争的候选却是其他图片，因此两个方向的损失可能不同。
        return sum(losses) / len(losses)

    def rank(self, scores):
        """Provided: Rank candidates using Python's stable basic list sorting."""
        # Step 1: Create candidate indices using the standard range/list functions.
        order = list(range(len(scores)))

        # Step 2: Sort indices by descending score; stable ties keep original order.
        order.sort(key=lambda index: -float(scores[index]))

        # Step 3: Return integer indices; order[:5] gives Top-5.
        return np.array(order, dtype='int64')
