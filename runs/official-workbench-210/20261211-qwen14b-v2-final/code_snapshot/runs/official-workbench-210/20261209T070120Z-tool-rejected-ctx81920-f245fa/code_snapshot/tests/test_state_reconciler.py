import unittest

from recovery_manager import StateReconciler


class StateReconcilerTests(unittest.TestCase):
    def setUp(self):
        self.reconciler = StateReconciler()
        self.expected = {
            "recipient": "fatima.khan@atlas.com",
            "subject": "Annual Budget Planning Session",
            "body": "Remember to attend this event.",
        }
        self.initial = [
            {
                "email_id": "00000001",
                "sender/recipient": "old@example.com",
                "subject": "Old subject",
                "body": "Old body",
            }
        ]

    def test_confirmed_present(self):
        current = self.initial + [
            {
                "email_id": "00000002",
                "sender/recipient": "fatima.khan@atlas.com",
                "subject": "Annual Budget Planning Session",
                "body": "Remember to attend this event.",
            }
        ]

        result = self.reconciler.reconcile_send_state(
            self.initial, current, self.expected
        )

        self.assertEqual(result["status"], "confirmed_present")
        self.assertEqual(result["matching_count"], 1)
        self.assertEqual(result["unexpected_count"], 0)
        self.assertTrue(result["side_effect_detected"])

    def test_confirmed_absent(self):
        result = self.reconciler.reconcile_send_state(
            self.initial, self.initial, self.expected
        )

        self.assertEqual(result["status"], "confirmed_absent")
        self.assertEqual(result["added_emails"], [])
        self.assertFalse(result["side_effect_detected"])

    def test_duplicate_present(self):
        current = self.initial + [
            {
                "email_id": "00000002",
                "sender/recipient": "fatima.khan@atlas.com",
                "subject": "Annual Budget Planning Session",
                "body": "Remember to attend this event.",
            },
            {
                "email_id": "00000003",
                "sender/recipient": "fatima.khan@atlas.com",
                "subject": "Annual Budget Planning Session",
                "body": "Remember to attend this event.",
            },
        ]

        result = self.reconciler.reconcile_send_state(
            self.initial, current, self.expected
        )

        self.assertEqual(result["status"], "duplicate_present")
        self.assertEqual(result["matching_count"], 2)
        self.assertEqual(result["duplicate_count"], 1)

    def test_unexpected_present(self):
        current = self.initial + [
            {
                "email_id": "00000002",
                "sender/recipient": "wrong@example.com",
                "subject": "Unexpected subject",
                "body": "Unexpected body",
            }
        ]

        result = self.reconciler.reconcile_send_state(
            self.initial, current, self.expected
        )

        self.assertEqual(result["status"], "unexpected_present")
        self.assertEqual(result["matching_count"], 0)
        self.assertEqual(result["unexpected_count"], 1)

    def test_expected_email_requires_required_fields(self):
        with self.assertRaisesRegex(ValueError, "recipient"):
            self.reconciler.reconcile_send_state(
                self.initial,
                self.initial,
                {"subject": self.expected["subject"], "body": self.expected["body"]},
            )


if __name__ == "__main__":
    unittest.main()
