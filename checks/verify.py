"""Run from the project root with python -m checks.verify after test.py --check."""
from test import Test  # Sets the same OpenBLAS default before importing NumPy.
import math
import numpy as np


def compare_reference(lab):
    with np.load(lab.root / 'demo_data/reference.npz', allow_pickle=False) as ref:
        tokens = lab.model.preprocess_text([row['text'] for row in lab.gallery])
        assert (tokens == ref['tokens']).all()
        print('Identical token IDs:', tokens.size)
        for name, features in [('image', lab.images), ('text', lab.texts)]:
            target = ref[name + '_embeddings']
            error = abs(features - target)
            norms = np.sqrt((features * features).sum(axis=1))
            assert features.shape == target.shape == (10, 512)
            assert (error <= 5e-5 + 5e-4 * abs(target)).all()
            assert abs(norms - 1).max() < 1e-6
            print(f'{name}: max |error| {error.max():.9g}, mean {error.mean():.9g}, '
                  f'max |norm - 1| {abs(norms - 1).max():.9g}')


def check_loss(lab, scores):
    model = lab.model
    images, texts = lab.images, lab.texts
    scale = float(np.exp(model.weights['logit_scale']))
    # Independent scalar computation relative to each correct logit.
    # Bound to this small, fixed gallery with moderately scaled scores.
    def average_nll(rows):
        total = 0.0
        for i, row in enumerate(rows):
            total += math.log(sum(math.exp(scale * (float(s) - float(row[i]))) for s in row))
        return total / len(rows)

    forward, backward = average_nll(scores), average_nll(scores.T)
    loss = model.contrastive_loss(images, texts)
    # 只交换前两条文本，制造两对错配，验证损失会随配对关系改变。
    swapped = np.concatenate([texts[1:2], texts[:1], texts[2:]])
    wrong = model.contrastive_loss(images, swapped)
    print(f'Scale {scale:.8f}, image -> text {forward:.10g}, text -> image {backward:.10g}')
    print(f'Loss {loss:.12g}, after swapping text 1 and 2: {wrong:.12g}')
    assert abs(loss - (forward + backward) / 2) < 2e-7
    wrong_scores = model.similarity(images, swapped)
    reference_wrong = (average_nll(wrong_scores) + average_nll(wrong_scores.T)) / 2
    assert wrong > loss and abs(wrong - reference_wrong) < 1e-5
    # 单个候选的概率是 1。重复相同的图文对后，两个候选各占一半，损失应为 log(2)。
    assert model.contrastive_loss(images[:1], texts[:1]) == 0.0
    tied = np.stack([texts[0], texts[0]])
    pair = np.stack([images[0], images[0]])
    assert abs(model.contrastive_loss(pair, tied) - math.log(2)) < 1e-6


def check_sequences(lab):
    model = lab.model
    # 前两句只在首个 EOT 之后有差异，编码结果应一致。第三句检查截断后是否保留 EOT。
    tokens = model.preprocess_text(['a panda', 'a panda <end_of_text> in a museum', 'bird ' * 100])
    assert tokens[2, -1] == 49407
    features = model.text_encoder(tokens)
    delta = abs(features[0] - features[1]).max()
    print(f'Change after first EOT: {delta:.9g}')
    assert delta < 1e-6
    batch = np.concatenate([model.preprocess_image(lab.image_root / row['image'])
                            for row in lab.gallery[:2]])
    assert abs(model.image_encoder(batch) - lab.images[:2]).max() < 5e-5


def show_rankings(lab, scores):
    for case in lab.demo['cases']:
        i = case['query_index']
        row = scores[:, i] if case['direction'] == 'text_to_image' else scores[i]
        first, second = lab.model.rank(row)[:2]
        assert lab.gallery[first]['article_id'] == case['expected_article_id']
        print(f"{case['case_id']}  #{first + 1:02} {row[first]:.6f}  "
              f"#{second + 1:02} {row[second]:.6f}  gap {row[first] - row[second]:.6f}")
    for query in ('a giant panda', 'a painting', 'a woman restoring a painting', 'a basketball player'):
        results = lab.text_to_image(query, top_k=2)
        print(query, [(r['article_id'][:12], round(r['score'], 6)) for r in results])
    photo = lab.image_root / lab.gallery[1]['image']
    print('Image #02', [(r['headline'], round(r['score'], 6)) for r in lab.image_to_text(photo, 2)])


def main():
    lab = Test()
    scores = lab.model.similarity(lab.images, lab.texts)
    compare_reference(lab)
    check_loss(lab, scores)
    check_sequences(lab)
    show_rankings(lab, scores)


if __name__ == '__main__':
    main()
