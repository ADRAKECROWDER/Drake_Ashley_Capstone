import unittest

class GateDemo(unittest.TestCase):
    def test_intentional_failure(self):
        self.assertEqual(1, 2, 'Intentional failure to show the deployment gate')
