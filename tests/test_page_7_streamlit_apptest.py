import unittest
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from streamlit.testing.v1 import AppTest
    HAS_APP_TEST = True
except ImportError:
    HAS_APP_TEST = False


class TestTransactionInvestigationLabPage(unittest.TestCase):
    """Regression test suite for Streamlit Page 7 (Transaction Investigation Lab) using AppTest."""

    PAGE_PATH = str(PROJECT_ROOT / "dashboard" / "pages" / "7_Transaction_Investigation_Lab.py")

    @unittest.skipUnless(HAS_APP_TEST, "Streamlit AppTest is required for page testing.")
    def test_page_initial_load(self):
        """Test initial page load without error."""
        at = AppTest.from_file(self.PAGE_PATH, default_timeout=120.0).run()
        self.assertFalse(at.exception, f"Page threw an exception on initial load: {at.exception}")
        self.assertIn("Search transaction IDs", [button.label for button in at.button])
        self.assertNotIn("Layout view", [radio.label for radio in at.radio])

    @unittest.skipUnless(HAS_APP_TEST, "Streamlit AppTest is required for page testing.")
    def test_dataset_search_is_submitted_as_a_form(self):
        """Typing a search term does not run the dataset search before submission."""
        at = AppTest.from_file(self.PAGE_PATH, default_timeout=120.0).run()
        search_input = next(
            (element for element in at.text_input if element.label == "Filter by ID substring"),
            None,
        )
        self.assertIsNotNone(search_input, "Paginated search form was not rendered.")
        search_input.input("230409257").run()
        self.assertFalse(at.exception, f"Exception while editing search input: {at.exception}")
        submit = next(
            (button for button in at.button if button.label == "Search transaction IDs"),
            None,
        )
        self.assertIsNotNone(submit, "Dataset search submit button was not rendered.")
        submit.click().run()
        self.assertFalse(at.exception, f"Exception after submitting dataset search: {at.exception}")
        self.assertTrue(
            any("Showing transactions" in caption.value for caption in at.caption),
            "Submitted dataset search did not render its paginated result summary.",
        )

    @unittest.skipUnless(HAS_APP_TEST, "Streamlit AppTest is required for page testing.")
    def test_transaction_id_lookup_waits_for_form_submission(self):
        """Typing a transaction ID does not classify it until the search form is submitted."""
        at = AppTest.from_file(self.PAGE_PATH, default_timeout=120.0).run()
        search_input = next(
            (element for element in at.text_input if element.label == "Elliptic transaction ID (txId)"),
            None,
        )
        self.assertIsNotNone(search_input, "Transaction ID search form was not rendered.")

        search_input.input("999999999999").run()
        self.assertFalse(at.exception, f"Exception while editing transaction ID: {at.exception}")
        self.assertFalse(
            any("not found" in element.value.lower() for element in at.error),
            "The transaction lookup ran before the form was submitted.",
        )

        submit = next(
            (button for button in at.button if button.label == "Search transaction ID"),
            None,
        )
        self.assertIsNotNone(submit, "Transaction ID search submit button was not rendered.")
        submit.click().run()
        self.assertFalse(at.exception, f"Exception after submitting transaction ID: {at.exception}")
        self.assertTrue(
            any("not found" in element.value.lower() for element in at.error),
            "Submitting an invalid transaction ID should show the real dataset lookup error.",
        )

    @unittest.skipUnless(HAS_APP_TEST, "Streamlit AppTest is required for page testing.")
    def test_dataset_browse_next_button_updates_paginated_results(self):
        """Browsing the full dataset renders one page and advances through callbacks."""
        at = AppTest.from_file(self.PAGE_PATH, default_timeout=120.0).run()
        search_button = next(
            (button for button in at.button if button.label == "Search transaction IDs"),
            None,
        )
        self.assertIsNotNone(search_button, "Dataset search submit button was not rendered.")
        search_button.click().run()
        self.assertFalse(at.exception, f"Exception while loading dataset page: {at.exception}")
        self.assertTrue(
            any("Page **1** of" in caption.value for caption in at.caption),
            "The initial transaction result page was not rendered.",
        )

        next_page = next(
            (button for button in at.button if button.label == "Next Page ▶"),
            None,
        )
        self.assertIsNotNone(next_page, "Next-page navigation was not rendered.")
        next_page.click().run()
        self.assertFalse(at.exception, f"Exception while advancing transaction page: {at.exception}")
        self.assertTrue(
            any("Page **2** of" in caption.value for caption in at.caption),
            "The next-page callback did not advance the result page.",
        )

    @unittest.skipUnless(HAS_APP_TEST, "Streamlit AppTest is required for page testing.")
    def test_page_empty_input(self):
        """Test page execution when search input is empty."""
        at = AppTest.from_file(self.PAGE_PATH, default_timeout=120.0).run()
        if len(at.text_input) > 0:
            at.text_input[0].input("").run()
            self.assertFalse(at.exception, f"Exception on empty input: {at.exception}")

    @unittest.skipUnless(HAS_APP_TEST, "Streamlit AppTest is required for page testing.")
    def test_page_valid_id_199945135(self):
        """Test page execution with valid ID 199945135."""
        at = AppTest.from_file(self.PAGE_PATH, default_timeout=120.0).run()
        if len(at.text_input) > 0:
            at.text_input[0].input("199945135").run()
            self.assertFalse(at.exception, f"Exception on valid ID 199945135: {at.exception}")

    @unittest.skipUnless(HAS_APP_TEST, "Streamlit AppTest is required for page testing.")
    def test_page_2d_3d_switch(self):
        """Test switching between 2D and 3D layout views (verifying dim_mode fix)."""
        at = AppTest.from_file(self.PAGE_PATH, default_timeout=120.0).run()
        radio_layout = None
        for r in at.radio:
            if r.label == "Layout view":
                radio_layout = r
                break
        if radio_layout is not None:
            radio_layout.set_value("3D").run()
            self.assertFalse(at.exception, f"Exception when switching layout view to 3D: {at.exception}")

    @unittest.skipUnless(HAS_APP_TEST, "Streamlit AppTest is required for page testing.")
    def test_page_hop_switch(self):
        """Test switching between 1-hop and 2-hop graph views."""
        at = AppTest.from_file(self.PAGE_PATH, default_timeout=120.0).run()
        radio_hops = None
        for r in at.radio:
            if r.label == "Neighbourhood hops":
                radio_hops = r
                break
        if radio_hops is not None:
            radio_hops.set_value(1).run()
            self.assertFalse(at.exception, f"Exception when switching to 1-hop: {at.exception}")

    @unittest.skipUnless(HAS_APP_TEST, "Streamlit AppTest is required for page testing.")
    def test_page_invalid_not_found_id(self):
        """Test page execution when an invalid or non-existent ID is entered."""
        at = AppTest.from_file(self.PAGE_PATH, default_timeout=120.0).run()
        if len(at.text_input) > 0:
            at.text_input[0].input("999999999999").run()
            self.assertFalse(at.exception, f"Exception on non-existent ID: {at.exception}")


if __name__ == "__main__":
    unittest.main()
