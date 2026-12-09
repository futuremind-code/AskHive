import unittest

from app.web_source_quality import (
    WebSourceQualityError,
    apply_web_source_quality,
    normalize_hostname,
    rank_web_results,
    source_quality_tier,
)


def evidence_with(results):
    return {
        "source": "Tavily web search",
        "retrieval_type": "web_search",
        "query": "latest space exploration",
        "results": results,
    }


class HostnameTests(unittest.TestCase):
    def test_normalizes_www_hostname(self):
        self.assertEqual(
            normalize_hostname(
                "https://www.nasa.gov/example"
            ),
            "nasa.gov",
        )

    def test_subdomain_is_preserved(self):
        self.assertEqual(
            normalize_hostname(
                "https://science.nasa.gov/example"
            ),
            "science.nasa.gov",
        )

    def test_invalid_url_returns_empty_hostname(self):
        self.assertEqual(
            normalize_hostname("not a url"),
            "",
        )


class QualityTierTests(unittest.TestCase):
    def test_government_source_has_highest_priority(self):
        self.assertEqual(
            source_quality_tier(
                "https://www.nasa.gov/example"
            ),
            0,
        )

    def test_educational_source_has_second_priority(self):
        self.assertEqual(
            source_quality_tier(
                "https://example.edu/research"
            ),
            1,
        )

    def test_institutional_source_precedes_general_source(self):
        self.assertLess(
            source_quality_tier(
                "https://www.britannica.com/example"
            ),
            source_quality_tier(
                "https://example.com/article"
            ),
        )

    def test_wikipedia_is_lower_priority(self):
        self.assertGreater(
            source_quality_tier(
                "https://en.wikipedia.org/wiki/Example"
            ),
            source_quality_tier(
                "https://example.com/article"
            ),
        )


class ResultRankingTests(unittest.TestCase):
    def test_social_media_source_is_removed(self):
        results = rank_web_results(
            [
                {
                    "title": "Facebook post",
                    "url": "https://facebook.com/example",
                    "content": "Weak evidence.",
                    "score": 0.99,
                },
                {
                    "title": "NASA release",
                    "url": "https://nasa.gov/example",
                    "content": "Primary evidence.",
                    "score": 0.75,
                },
            ]
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0]["title"],
            "NASA release",
        )

    def test_official_source_ranks_before_higher_score_social_source(self):
        results = rank_web_results(
            [
                {
                    "title": "Facebook post",
                    "url": "https://facebook.com/example",
                    "content": "Weak evidence.",
                    "score": 0.99,
                },
                {
                    "title": "NASA release",
                    "url": "https://nasa.gov/example",
                    "content": "Primary evidence.",
                    "score": 0.60,
                },
            ]
        )

        self.assertEqual(
            [item["title"] for item in results],
            ["NASA release"],
        )

    def test_relevance_score_orders_equal_quality_sources(self):
        results = rank_web_results(
            [
                {
                    "title": "Lower relevance",
                    "url": "https://alpha.example.com/article",
                    "score": 0.60,
                },
                {
                    "title": "Higher relevance",
                    "url": "https://beta.example.com/article",
                    "score": 0.90,
                },
            ]
        )

        self.assertEqual(
            [item["title"] for item in results],
            [
                "Higher relevance",
                "Lower relevance",
            ],
        )

    def test_original_order_breaks_equal_ties(self):
        results = rank_web_results(
            [
                {
                    "title": "First",
                    "url": "https://first.example.com",
                    "score": 0.80,
                },
                {
                    "title": "Second",
                    "url": "https://second.example.com",
                    "score": 0.80,
                },
            ]
        )

        self.assertEqual(
            [item["title"] for item in results],
            [
                "First",
                "Second",
            ],
        )


class EvidencePolicyTests(unittest.TestCase):
    def test_applies_quality_metadata(self):
        evidence = apply_web_source_quality(
            evidence_with(
                [
                    {
                        "title": "Social post",
                        "url": "https://facebook.com/example",
                        "score": 0.99,
                        "published_date": "Tue, 08 Dec 2026 19:00:00 GMT",
                    },
                    {
                        "title": "Official source",
                        "url": "https://nasa.gov/example",
                        "score": 0.70,
                        "published_date": "Tue, 08 Dec 2026 19:00:00 GMT",
                    },
                ]
            )
        )

        self.assertEqual(
            evidence["source_count_before_quality"],
            2,
        )
        self.assertEqual(
            evidence["source_count_after_quality"],
            1,
        )
        self.assertTrue(
            evidence["source_quality_applied"]
        )
        self.assertEqual(
            evidence["results"][0]["title"],
            "Official source",
        )

    def test_original_evidence_is_not_mutated(self):
        original = evidence_with(
            [
                {
                    "title": "Official source",
                    "url": "https://nasa.gov/example",
                    "score": 0.70,
                    "published_date": "Tue, 08 Dec 2026 19:00:00 GMT",
                }
            ]
        )

        filtered = apply_web_source_quality(original)

        self.assertIsNot(filtered, original)
        self.assertNotIn(
            "source_quality_applied",
            original,
        )

    def test_all_blocked_sources_fail_closed(self):
        with self.assertRaisesRegex(
            WebSourceQualityError,
            "no acceptable sources",
        ):
            apply_web_source_quality(
                evidence_with(
                    [
                        {
                            "title": "Facebook post",
                            "url": "https://facebook.com/example",
                            "published_date": "Tue, 08 Dec 2026 19:00:00 GMT",
                        },
                        {
                            "title": "Reddit post",
                            "url": "https://reddit.com/r/example",
                            "published_date": "Tue, 08 Dec 2026 19:00:00 GMT",
                        },
                    ]
                )
            )

    def test_non_web_evidence_passes_through(self):
        evidence = {
            "retrieval_type": "account_summary",
            "results": [{"content": "Hive evidence"}],
        }

        filtered = apply_web_source_quality(evidence)

        self.assertEqual(filtered, evidence)
        self.assertIsNot(filtered, evidence)


if __name__ == "__main__":
    unittest.main()


class EmptyEvidencePolicyTests(unittest.TestCase):
    def test_genuinely_empty_search_remains_empty(self):
        filtered = apply_web_source_quality(
            evidence_with([])
        )

        self.assertEqual(
            filtered["results"],
            [],
        )
        self.assertEqual(
            filtered["source_count_before_quality"],
            0,
        )
        self.assertEqual(
            filtered["source_count_after_quality"],
            0,
        )
        self.assertTrue(
            filtered["source_quality_applied"]
        )


class CandidatePoolTests(unittest.TestCase):
    def test_ten_candidates_are_reduced_to_best_five(self):
        results = [
            {
                "title": f"General {index}",
                "url": f"https://example{index}.com/article",
                "score": 0.90 - (index * 0.01),
                "published_date": "Tue, 08 Dec 2026 19:00:00 GMT",
            }
            for index in range(8)
        ]

        results.extend(
            [
                {
                    "title": "NASA Primary",
                    "url": "https://nasa.gov/primary",
                    "score": 0.50,
                    "published_date": "Tue, 08 Dec 2026 19:00:00 GMT",
                },
                {
                    "title": "University Research",
                    "url": "https://example.edu/research",
                    "score": 0.55,
                    "published_date": "Tue, 08 Dec 2026 19:00:00 GMT",
                },
            ]
        )

        filtered = apply_web_source_quality(
            evidence_with(results),
            max_results=5,
        )

        self.assertEqual(
            filtered["source_count_before_quality"],
            10,
        )
        self.assertEqual(
            filtered["source_count_after_quality"],
            5,
        )
        self.assertEqual(
            len(filtered["results"]),
            5,
        )

        titles = [
            item["title"]
            for item in filtered["results"]
        ]

        self.assertEqual(
            titles[:2],
            [
                "NASA Primary",
                "University Research",
            ],
        )


class RecencyParsingTests(unittest.TestCase):
    def test_detects_recency_sensitive_query(self):
        from app.web_source_quality import (
            is_recency_sensitive_query,
        )

        self.assertTrue(
            is_recency_sensitive_query(
                "What are the latest developments?"
            )
        )
        self.assertTrue(
            is_recency_sensitive_query(
                "Current space exploration programs"
            )
        )
        self.assertFalse(
            is_recency_sensitive_query(
                "Explain how space exploration works"
            )
        )

    def test_parses_rfc_published_date(self):
        from datetime import timezone
        from app.web_source_quality import (
            parse_published_date,
        )

        parsed = parse_published_date(
            "Tue, 08 Dec 2026 19:00:00 GMT"
        )

        self.assertIsNotNone(parsed)
        self.assertEqual(
            parsed.tzinfo,
            timezone.utc,
        )
        self.assertEqual(
            parsed.year,
            2026,
        )

    def test_invalid_date_returns_none(self):
        from app.web_source_quality import (
            parse_published_date,
        )

        self.assertIsNone(
            parse_published_date("not a date")
        )


class FreshnessBucketTests(unittest.TestCase):
    def test_assigns_expected_freshness_buckets(self):
        from datetime import datetime, timezone
        from app.web_source_quality import (
            freshness_bucket,
        )

        now = datetime(
            2026,
            12,
            8,
            21,
            0,
            tzinfo=timezone.utc,
        )

        self.assertEqual(
            freshness_bucket(
                "Tue, 08 Dec 2026 19:00:00 GMT",
                now=now,
            ),
            0,
        )
        self.assertEqual(
            freshness_bucket(
                "Mon, 22 Jun 2026 16:00:00 GMT",
                now=now,
            ),
            1,
        )
        self.assertEqual(
            freshness_bucket(
                "Wed, 04 Feb 2026 16:00:00 GMT",
                now=now,
            ),
            2,
        )
        self.assertEqual(
            freshness_bucket(
                "Mon, 01 Dec 2025 16:00:00 GMT",
                now=now,
            ),
            3,
        )
        self.assertEqual(
            freshness_bucket(
                "date unavailable",
                now=now,
            ),
            4,
        )

    def test_future_date_is_not_treated_as_fresh(self):
        from datetime import datetime, timezone
        from app.web_source_quality import (
            freshness_bucket,
        )

        now = datetime(
            2026,
            12,
            8,
            21,
            0,
            tzinfo=timezone.utc,
        )

        self.assertEqual(
            freshness_bucket(
                "Wed, 09 Dec 2026 21:00:00 GMT",
                now=now,
            ),
            4,
        )


class RecencyRankingTests(unittest.TestCase):
    def test_latest_query_prefers_fresh_secondary_over_old_official(self):
        from datetime import datetime, timezone

        now = datetime(
            2026,
            12,
            8,
            21,
            0,
            tzinfo=timezone.utc,
        )

        results = rank_web_results(
            [
                {
                    "title": "Old NASA retrospective",
                    "url": "https://nasa.gov/old",
                    "published_date": (
                        "Tue, 16 Dec 2025 19:00:00 GMT"
                    ),
                    "score": 0.95,
                },
                {
                    "title": "Fresh reporting",
                    "url": "https://example.com/fresh",
                    "published_date": (
                        "Tue, 08 Dec 2026 19:00:00 GMT"
                    ),
                    "score": 0.70,
                },
            ],
            query="latest space exploration developments",
            now=now,
        )

        self.assertEqual(
            [item["title"] for item in results],
            [
                "Fresh reporting",
                "Old NASA retrospective",
            ],
        )

    def test_latest_query_uses_authority_within_same_freshness_bucket(self):
        from datetime import datetime, timezone

        now = datetime(
            2026,
            12,
            8,
            21,
            0,
            tzinfo=timezone.utc,
        )

        results = rank_web_results(
            [
                {
                    "title": "Fresh general source",
                    "url": "https://example.com/fresh",
                    "published_date": (
                        "Tue, 08 Dec 2026 18:00:00 GMT"
                    ),
                    "score": 0.95,
                },
                {
                    "title": "Fresh NASA source",
                    "url": "https://nasa.gov/fresh",
                    "published_date": (
                        "Tue, 08 Dec 2026 17:00:00 GMT"
                    ),
                    "score": 0.60,
                },
            ],
            query="latest space exploration developments",
            now=now,
        )

        self.assertEqual(
            [item["title"] for item in results],
            [
                "Fresh NASA source",
                "Fresh general source",
            ],
        )

    def test_non_current_query_keeps_authority_first_order(self):
        from datetime import datetime, timezone

        now = datetime(
            2026,
            12,
            8,
            21,
            0,
            tzinfo=timezone.utc,
        )

        results = rank_web_results(
            [
                {
                    "title": "Old NASA source",
                    "url": "https://nasa.gov/old",
                    "published_date": (
                        "Tue, 16 Dec 2025 19:00:00 GMT"
                    ),
                    "score": 0.50,
                },
                {
                    "title": "Fresh general source",
                    "url": "https://example.com/fresh",
                    "published_date": (
                        "Tue, 08 Dec 2026 19:00:00 GMT"
                    ),
                    "score": 0.99,
                },
            ],
            query="history of space exploration",
            now=now,
        )

        self.assertEqual(
            [item["title"] for item in results],
            [
                "Old NASA source",
                "Fresh general source",
            ],
        )

    def test_policy_records_recency_ranking_metadata(self):
        from datetime import datetime, timezone

        now = datetime(
            2026,
            12,
            8,
            21,
            0,
            tzinfo=timezone.utc,
        )

        filtered = apply_web_source_quality(
            evidence_with(
                [
                    {
                        "title": "Fresh source",
                        "url": "https://example.com/fresh",
                        "published_date": (
                            "Tue, 08 Dec 2026 19:00:00 GMT"
                        ),
                    }
                ]
            ),
            now=now,
        )

        self.assertTrue(
            filtered["recency_ranking_applied"]
        )


class FreshnessCutoffTests(unittest.TestCase):
    def setUp(self):
        from datetime import datetime, timezone

        self.now = datetime(
            2026,
            12,
            8,
            21,
            0,
            tzinfo=timezone.utc,
        )

    def test_latest_query_removes_source_older_than_one_year(self):
        from app.web_source_quality import (
            filter_results_by_freshness,
        )

        results = filter_results_by_freshness(
            [
                {
                    "title": "Fresh source",
                    "url": "https://example.com/fresh",
                    "published_date": (
                        "Tue, 08 Dec 2026 19:00:00 GMT"
                    ),
                },
                {
                    "title": "Stale source",
                    "url": "https://example.com/stale",
                    "published_date": (
                        "Thu, 07 Jun 2018 18:13:42 GMT"
                    ),
                },
            ],
            query="latest AI news",
            now=self.now,
        )

        self.assertEqual(
            [item["title"] for item in results],
            ["Fresh source"],
        )

    def test_source_exactly_at_cutoff_is_retained(self):
        from app.web_source_quality import (
            is_within_freshness_cutoff,
        )

        self.assertTrue(
            is_within_freshness_cutoff(
                "Tue, 08 Dec 2025 21:00:00 GMT",
                now=self.now,
            )
        )

    def test_source_older_than_cutoff_is_rejected(self):
        from app.web_source_quality import (
            is_within_freshness_cutoff,
        )

        self.assertFalse(
            is_within_freshness_cutoff(
                "Mon, 08 Dec 2025 20:59:59 GMT",
                now=self.now,
            )
        )

    def test_missing_date_is_rejected_for_latest_query(self):
        from app.web_source_quality import (
            filter_results_by_freshness,
        )

        results = filter_results_by_freshness(
            [
                {
                    "title": "Undated source",
                    "url": "https://example.com/undated",
                }
            ],
            query="latest AI news",
            now=self.now,
        )

        self.assertEqual(results, [])

    def test_invalid_date_is_rejected_for_latest_query(self):
        from app.web_source_quality import (
            filter_results_by_freshness,
        )

        results = filter_results_by_freshness(
            [
                {
                    "title": "Invalid date",
                    "url": "https://example.com/invalid",
                    "published_date": "date unavailable",
                }
            ],
            query="latest AI news",
            now=self.now,
        )

        self.assertEqual(results, [])

    def test_future_date_is_rejected_for_latest_query(self):
        from app.web_source_quality import (
            filter_results_by_freshness,
        )

        results = filter_results_by_freshness(
            [
                {
                    "title": "Future source",
                    "url": "https://example.com/future",
                    "published_date": (
                        "Wed, 09 Dec 2026 21:00:00 GMT"
                    ),
                }
            ],
            query="latest AI news",
            now=self.now,
        )

        self.assertEqual(results, [])

    def test_non_current_query_preserves_old_and_undated_sources(self):
        from app.web_source_quality import (
            filter_results_by_freshness,
        )

        source_results = [
            {
                "title": "Historical source",
                "url": "https://example.com/history",
                "published_date": (
                    "Thu, 07 Jun 2018 18:13:42 GMT"
                ),
            },
            {
                "title": "Undated source",
                "url": "https://example.com/undated",
            },
        ]

        results = filter_results_by_freshness(
            source_results,
            query="history of artificial intelligence",
            now=self.now,
        )

        self.assertEqual(
            [item["title"] for item in results],
            [
                "Historical source",
                "Undated source",
            ],
        )

    def test_policy_records_freshness_metadata(self):
        filtered = apply_web_source_quality(
            evidence_with(
                [
                    {
                        "title": "Fresh source",
                        "url": "https://example.com/fresh",
                        "published_date": (
                            "Tue, 08 Dec 2026 19:00:00 GMT"
                        ),
                    },
                    {
                        "title": "Stale source",
                        "url": "https://example.com/stale",
                        "published_date": (
                            "Thu, 07 Jun 2018 18:13:42 GMT"
                        ),
                    },
                ]
            ),
            now=self.now,
        )

        self.assertTrue(
            filtered["freshness_cutoff_applied"]
        )
        self.assertEqual(
            filtered["freshness_cutoff_days"],
            365,
        )
        self.assertEqual(
            filtered["source_count_before_quality"],
            2,
        )
        self.assertEqual(
            filtered["source_count_after_freshness"],
            1,
        )
        self.assertEqual(
            filtered["source_count_after_quality"],
            1,
        )

    def test_all_stale_sources_fail_closed(self):
        from app.web_source_quality import (
            WebSourceQualityError,
        )

        with self.assertRaisesRegex(
            WebSourceQualityError,
            "no sufficiently fresh sources",
        ):
            apply_web_source_quality(
                evidence_with(
                    [
                        {
                            "title": "Old source",
                            "url": "https://example.com/old",
                            "published_date": (
                                "Thu, 07 Jun 2018 18:13:42 GMT"
                            ),
                        }
                    ]
                ),
                now=self.now,
            )
