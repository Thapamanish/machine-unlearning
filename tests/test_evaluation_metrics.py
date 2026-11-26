import unittest
from experiment.evaluation_metrics import classification

class MetricTests(unittest.TestCase):
    def test_counts_and_recall(self):
        truth=list(range(10))*2
        predicted=list(range(10))+[0]*10
        m=classification(truth,predicted)
        self.assertEqual(m['confusion_matrix'][3][0],1)
        self.assertEqual(m['target_recall'],.5)
        self.assertAlmostEqual(m['accuracy'],.55)
        self.assertAlmostEqual(m['macro_recall'],.55)
    def test_bad_inputs(self):
        with self.assertRaises(ValueError):classification([0],[0])
        with self.assertRaises(ValueError):classification(list(range(10)),list(range(9))+[10])
        with self.assertRaises(ValueError):classification([0],[])
if __name__=='__main__':unittest.main()
