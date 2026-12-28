"""检索回归测试。只用合成笔记，不需要加载生成模型。"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent import Agent, supported_numbers
from retrieval import Passage, make_index
from semantic import Encoder, SemanticRetriever


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoder = Encoder()

    def test_unit_conversion(self):
        source = "保存五年，最多连续使用一小时。"
        self.assertTrue(supported_numbers("保存5年。", source))
        self.assertTrue(supported_numbers("1小时", source))
        self.assertFalse(supported_numbers("保存5天。", source))
        self.assertFalse(supported_numbers("保存15年。", source))
        self.assertFalse(supported_numbers("5年，5台", source))
        self.assertFalse(supported_numbers("显卡是 RTX 4090。", source))
        self.assertFalse(supported_numbers("5小时", "运行十五小时"))
        self.assertTrue(supported_numbers("90天", "保留九十天。"))

    def test_semantic_retrieval(self):
        ps=[Passage("复核.md",1,"两位标注员分别打分。若评分不一致，由第三名评审裁定。"),
            Passage("观测.md",1,"山地站使用电池供电，温度记录间隔为 30 分钟。")]
        question="两个人给出的分数有分歧时谁做决定？"
        self.assertEqual(make_index(ps, "tfidf").search(question), [])
        ix=SemanticRetriever(ps,self.encoder)
        self.assertEqual(ix.search(question)[0][0].ref,"复核.md#1")
        self.assertEqual(ix.search("  "),[])
        self.assertEqual(ix.matrix.shape, (2,512))
        self.assertEqual(self.encoder.session.get_providers(), ["CPUExecutionProvider"])
        with self.assertRaises(ValueError):
            ix.search(question,k=0)

    def test_long_paragraph(self):
        target="长度测量仪器的校准周期为三个月，维护工作由设备管理处负责。"
        ps=[Passage("设备.md",4,"天气晴朗，微风。"*160+target)]
        ix=SemanticRetriever(ps,self.encoder)
        results=ix.search("测量仪器校准周期为多久？",k=5)
        self.assertEqual(len(results),1)
        self.assertEqual(results[0][0].number,4)
        self.assertIn(target,results[0][0].text)
        self.assertLessEqual(len(results[0][0].text),448)
        self.assertGreater(len(ix.parts),1)

    def test_refresh(self):
        with TemporaryDirectory() as tmp:
            a=Agent(Path(tmp))
            f=Path(tmp)/"笔记.md"
            f.write_text("海岸站每隔十五分钟记录气温。",encoding="utf-8")
            with patch.object(a.engine, "select", return_value=0),patch.object(a.engine, "generate",return_value="依据不足"):
                a.ask("气温记录间隔是多少？")
                old=a.index
                a.ask("气温记录间隔是多少？")
                self.assertIs(a.index,old)
                f.write_text("山地站每隔三十分钟记录气温。",encoding="utf-8")
                a.ask("气温记录间隔是多少？")
                self.assertIsNot(a.index,old)
                self.assertIn("山地站",a.index.passages[0].text)
                a.ask("气温记录间隔是多少？",method="tfidf")
                self.assertEqual(a.index_method,"tfidf")
            a.release()
            self.assertIsNone(a.index)


if __name__=="__main__":
    unittest.main(verbosity=2)
