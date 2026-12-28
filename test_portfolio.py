"""不加载权重，独立核对发布快照与 README 的实验口径。"""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).parent


def block(page, name):
    return json.loads(page.split(f'id="{name}">', 1)[1].split('</script>', 1)[0])


class SnapshotTests(unittest.TestCase):
    def test_retrieval_and_answer_counts(self):
        page = (ROOT / "语义检索实验.html").read_text(encoding="utf8")
        sets, answers = block(page, "record"), block(page, "live")
        self.assertEqual(len(sets), 2)
        total = 0
        for ds, expected in zip(sets, [(13,14,3,2), (8,9,3,3)]):
            rows = ds["rows"]
            metrics = []
            for method, threshold in (("tfidf",0), ("bge",.40)):
                ok = extra = 0
                for r in rows:
                    found = {ref for ref, score in r[method][:2] if score >= threshold}
                    if r["gold"]:
                        ok += set(r["gold"]) <= found
                    else:
                        extra += bool(found)
                metrics.append((ok, extra))
            self.assertEqual((*[x[0] for x in metrics], *[x[1] for x in metrics]), expected)
            for model, runs in answers[ds["title"]].items():
                for method, run in runs.items():
                    self.assertEqual([r['q'] for r in run], [r['q'] for r in rows])
                    total += len(run)
                    if len(rows)==13 and method=="bge":
                        shown=sum(r['shown'] and bool(r['refs']) and bool(x['gold']) for x,r in zip(rows,run))
                        self.assertEqual(shown,9 if model.startswith("Qwen") else 5)
        self.assertEqual(total,124)

    def test_classifier(self):
        report = json.loads((ROOT / "study_assets/training.json").read_text(encoding="utf8"))
        item = report['intent']
        self.assertEqual(item["counts"], [288,48,72])
        preds = [p.index(max(p)) for p in item["test_probs"]]
        self.assertEqual(sum(a==b for a,b in zip(preds,item["truth"])),65)
        self.assertEqual(sum(a==0 and b==2 for a,b in zip(preds,item["truth"])),5)


if __name__ == "__main__":
    unittest.main()
