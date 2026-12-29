"""Check pinned Telecom rules and the static agent-side tool inventory."""
from collections import Counter
import json
import unittest

from jsonschema import Draft202012Validator
from joint_telecom import ROOT, build


class TelecomTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = json.loads((ROOT/"catalog.json").read_bytes())

    def test_policy_verbatim(self):
        source = ROOT/"source"
        assembled = (b"<main_policy>\n" + (source/"main_policy.md").read_bytes()
                     + b"\n</main_policy>\n<tech_support_policy>\n"
                     + (source/"tech_support_manual.md").read_bytes()
                     + b"\n</tech_support_policy>")
        self.assertEqual(self.catalog["policy"].encode("utf8"), assembled)
        self.assertEqual(build(), self.catalog)

    def test_agent_scope_and_parameter_types(self):
        schemas = self.catalog["schemas"]
        self.assertEqual(set(schemas), {"get_customer_by_phone", "get_customer_by_id",
            "get_customer_by_name", "get_details_by_id", "suspend_line", "resume_line",
            "get_bills_for_customer", "send_payment_request", "get_data_usage",
            "enable_roaming", "disable_roaming", "transfer_to_human_agents", "refuel_data"})
        self.assertEqual(Counter(self.catalog["kinds"].values()), {"READ":6,"WRITE":6,"GENERIC":1})
        for name, schema in schemas.items():
            fn=schema["function"]
            self.assertEqual(schema["type"], "function")
            self.assertEqual(fn["name"], name)
            params=fn["parameters"]
            Draft202012Validator.check_schema(params)
            self.assertNotIn("self", params["properties"])
            self.assertTrue(all(p["description"] for p in params["properties"].values()))
        bill=schemas["get_bills_for_customer"]["function"]["parameters"]
        self.assertEqual(bill["required"], ["customer_id"])
        self.assertEqual(bill["properties"]["limit"]["default"], 12)
        self.assertEqual(bill["properties"]["limit"]["type"], "integer")
        usage=schemas["refuel_data"]["function"]["parameters"]
        self.assertEqual(usage["properties"]["gb_amount"]["type"], "number")
        self.assertEqual(schemas["get_customer_by_name"]["function"]["parameters"]["required"],
                         ["full_name","dob"])


if __name__=="__main__":
    unittest.main()
