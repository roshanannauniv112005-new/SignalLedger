"""Offline checks for Notion endpoint methods and cursor pagination."""
from __future__ import annotations

import unittest
from urllib.parse import parse_qs, urlsplit

from notion_connector import NotionConnector


class NotionPaginationTests(unittest.TestCase):
    def setUp(self):
        self.connector = NotionConnector(token="test-token")
        self.calls = []
        self.pages = [
            {"results": [{"id": "first"}], "has_more": True, "next_cursor": "cursor/2"},
            {"results": [{"id": "second"}], "has_more": False, "next_cursor": None},
        ]

        def fake_request(method, path, body=None):
            self.calls.append((method, path, body))
            return self.pages.pop(0)

        self.connector._request = fake_request

    def test_block_children_pagination_uses_get_and_query_parameters(self):
        blocks = list(self.connector._blocks("block/id"))

        self.assertEqual([block["id"] for block in blocks], ["first", "second"])
        self.assertEqual([call[0] for call in self.calls], ["GET", "GET"])
        self.assertIsNone(self.calls[0][2])
        first_query = parse_qs(urlsplit(self.calls[0][1]).query)
        second_query = parse_qs(urlsplit(self.calls[1][1]).query)
        self.assertEqual(urlsplit(self.calls[0][1]).path, "/blocks/block%2Fid/children")
        self.assertEqual(first_query, {"page_size": ["100"]})
        self.assertEqual(second_query, {"page_size": ["100"], "start_cursor": ["cursor/2"]})

    def test_search_pagination_remains_post(self):
        pages = list(self.connector.search_pages("Project X"))

        self.assertEqual([page["id"] for page in pages], ["first", "second"])
        self.assertEqual([call[0] for call in self.calls], ["POST", "POST"])
        self.assertEqual(self.calls[0][1], "/search")
        self.assertEqual(self.calls[0][2]["query"], "Project X")
        self.assertEqual(self.calls[1][2]["start_cursor"], "cursor/2")


if __name__ == "__main__":
    unittest.main()
