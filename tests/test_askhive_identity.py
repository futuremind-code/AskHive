import unittest

from app.askhive_identity import (
    ASK_HIVE_UPDATES,
    PROGRAMMER,
    find_update,
    is_programmer_question,
    is_updates_question,
    list_recent_updates,
    programmer_answer,
    render_recent_updates,
    render_update_details,
    wants_update_details,
)


class ProgrammerIdentityTests(unittest.TestCase):
    def test_programmer_is_futuremind(self):
        self.assertEqual(
            PROGRAMMER,
            "futuremind",
        )

    def test_programmer_answer_is_deterministic(self):
        self.assertEqual(
            programmer_answer(),
            "My programmer is futuremind.",
        )

    def test_detects_who_programmed_you(self):
        self.assertTrue(
            is_programmer_question(
                "Who programmed you?"
            )
        )

    def test_detects_ask_hive_creator_question(self):
        self.assertTrue(
            is_programmer_question(
                "Who created Ask Hive?"
            )
        )

    def test_detects_programmer_question(self):
        self.assertTrue(
            is_programmer_question(
                "Who is your programmer?"
            )
        )

    def test_unrelated_question_is_not_programmer_question(self):
        self.assertFalse(
            is_programmer_question(
                "Who are the current Hive witnesses?"
            )
        )


class UpdateRegistryTests(unittest.TestCase):
    def test_registry_has_unique_ids(self):
        ids = [
            update.id
            for update in ASK_HIVE_UPDATES
        ]

        self.assertEqual(
            len(ids),
            len(set(ids)),
        )

    def test_updates_have_required_content(self):
        for update in ASK_HIVE_UPDATES:
            self.assertTrue(update.id.strip())
            self.assertTrue(update.title.strip())
            self.assertTrue(update.summary.strip())
            self.assertTrue(update.details.strip())

    def test_list_returns_registry_contents(self):
        updates = list_recent_updates()

        self.assertEqual(
            updates,
            ASK_HIVE_UPDATES,
        )
        self.assertIsNot(
            updates,
            ASK_HIVE_UPDATES,
        )


class UpdateIntentTests(unittest.TestCase):
    def test_detects_recent_updates_question(self):
        self.assertTrue(
            is_updates_question(
                "What are your recent updates?"
            )
        )

    def test_detects_latest_ask_hive_updates_question(self):
        self.assertTrue(
            is_updates_question(
                "What are the latest Ask Hive updates?"
            )
        )

    def test_detects_whats_new_with_ask_hive(self):
        self.assertTrue(
            is_updates_question(
                "What's new with Ask Hive?"
            )
        )

    def test_unrelated_latest_news_is_not_ask_hive_update_request(self):
        self.assertFalse(
            is_updates_question(
                "What is the latest AI news?"
            )
        )

    def test_detects_detail_request(self):
        self.assertTrue(
            wants_update_details(
                "Tell me more details about that."
            )
        )


class UpdateLookupTests(unittest.TestCase):
    def test_finds_web_research_update(self):
        update = find_update(
            "Tell me more about the web research improvements."
        )

        self.assertIsNotNone(update)
        self.assertEqual(
            update.id,
            "web-research",
        )

    def test_finds_citation_update(self):
        update = find_update(
            "Give me details about the citation improvements."
        )

        self.assertIsNotNone(update)
        self.assertEqual(
            update.id,
            "citation-fidelity",
        )

    def test_finds_discord_update(self):
        update = find_update(
            "Tell me more about Discord support."
        )

        self.assertIsNotNone(update)
        self.assertEqual(
            update.id,
            "discord",
        )

    def test_unrelated_detail_request_returns_none(self):
        self.assertIsNone(
            find_update(
                "Tell me more about lunar exploration."
            )
        )


class UpdatePresentationTests(unittest.TestCase):
    def test_recent_updates_are_basic_by_default(self):
        rendered = render_recent_updates()

        for update in ASK_HIVE_UPDATES:
            self.assertIn(
                update.title,
                rendered,
            )
            self.assertIn(
                update.summary,
                rendered,
            )
            self.assertNotIn(
                update.details,
                rendered,
            )

    def test_detail_renderer_returns_selected_details(self):
        update = find_update(
            "Tell me more about source quality."
        )

        rendered = render_update_details(update)

        self.assertIn(
            update.title,
            rendered,
        )
        self.assertIn(
            update.details,
            rendered,
        )


if __name__ == "__main__":
    unittest.main()
