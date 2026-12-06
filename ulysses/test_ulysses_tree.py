from collections import Counter
import unittest

from ulysses_tree import iter_hierarchical_chunks, parse_document, preprocess_record, tree_from_dict


ORD = "\u00ba"
SECTION = "\u00a7"


def row_for(text, doc_id="DOC 1/2024", title=None):
    return {"_id": doc_id, "title": title or doc_id, "text": text}


class UlyssesPreprocessTests(unittest.TestCase):
    def test_signature_stamp_is_removed_and_paragraph_continues(self):
        row = row_for(
            "Texto antes.\n"
            "*CD\n123\n456\n400\n*\n"
            "Assinado eletronicamente pelo(a) Dep. Teste\n"
            "Para verificar a assinatura, acesse https://example.test/CD123\n"
            "PL\nn.\n1\n/2\n02\n4\nAp\nre\nse\nnt\na\u00e7\u00e3o\n: 1\n- M\nes\na\n"
            "2Texto depois."
        )
        record = preprocess_record(row)
        self.assertIn("Texto antes.", record["text"])
        self.assertIn("Texto depois.", record["text"])
        self.assertNotIn("Assinado eletronicamente", record["text"])
        self.assertEqual(record["preprocess_stats"]["signature_blocks_removed"], 1)

    def test_short_signature_fragment_is_removed(self):
        row = row_for(
            "Texto antes.\n"
            "*CD\n\n*Lex\n\nn.\n\n0/\n\n: 1 2/\n\n/2\n\n:5\n\n- M\n"
            "Texto depois."
        )
        record = preprocess_record(row)
        self.assertIn("Texto antes.", record["text"])
        self.assertIn("Texto depois.", record["text"])
        self.assertNotIn("*CD", record["text"])
        self.assertNotIn("*Lex", record["text"])
        self.assertGreaterEqual(record["preprocess_stats"]["signature_fragments_removed"], 1)

    def test_signature_fragment_with_spaced_cd_digits_is_removed(self):
        row = row_for(
            "Texto antes.\n"
            "*C D21\n\n0*\n\nn.\n\n1/\n\n: 3 1/\n\n/2\n\n:3\n\n- M\n"
            "Texto depois."
        )
        record = preprocess_record(row)
        self.assertIn("Texto antes.", record["text"])
        self.assertIn("Texto depois.", record["text"])
        self.assertNotIn("*C D21", record["text"])
        self.assertGreaterEqual(record["preprocess_stats"]["signature_fragments_removed"], 1)

    def test_short_cd_fragment_without_m_marker_is_removed(self):
        row = row_for(
            "Texto antes.\n"
            "*CD\n\n* n.\n\n3/\n\n: 0 9/\n\n/2\n\n:4\n"
            "Texto depois."
        )
        record = preprocess_record(row)
        self.assertIn("Texto antes.", record["text"])
        self.assertIn("Texto depois.", record["text"])
        self.assertNotIn("*CD", record["text"])
        self.assertNotIn("n. 3/", record["text"])
        self.assertGreaterEqual(record["preprocess_stats"]["signature_fragments_removed"], 1)

    def test_cd_fragment_with_textual_noise_is_removed_without_eating_following_text(self):
        row = row_for(
            "Antes do carimbo "
            "*CD\n\n* r C (P /A P) , a R_\n\n2, . 1\n\n, \u00a7\n\n"
            "\u00ba, /c . 2 \u00ba, n.\n\n6. n.\n\n0/\n\n: 1 9/\n\n/2\n\n:2\n"
            "CAMARA DOS DEPUTADOS inovacao restritiva."
        )
        record = preprocess_record(row)
        self.assertIn("Antes do carimbo", record["text"])
        self.assertIn("CAMARA DOS DEPUTADOS inovacao restritiva.", record["text"])
        self.assertNotIn("*CD", record["text"])
        self.assertNotIn("R_", record["text"])
        self.assertGreaterEqual(record["preprocess_stats"]["signature_fragments_removed"], 1)

    def test_raw_pdf_cd_fragment_is_removed_after_numeric_line_cleanup(self):
        row = row_for(
            "Texto antes.\n"
            "*CD\n201\n724\n631\n800\n*\nIN\nC \nn.\n39\n3/\n20\n20\nAp\nre\nse\nnt\n"
            "acao\n: 0\n9/\n04\n/2\n02\n0 \n12\n:4\n0\n"
            "Texto depois."
        )
        record = preprocess_record(row)
        self.assertIn("Texto antes.", record["text"])
        self.assertIn("Texto depois.", record["text"])
        self.assertNotIn("*CD", record["text"])
        self.assertGreaterEqual(record["preprocess_stats"]["signature_fragments_removed"], 1)

    def test_orphan_cd_marker_is_removed_without_removing_following_title(self):
        row = row_for(
            "Deputado Teste "
            "*CD\n\n* INDICACAO No , DE 2019\n"
            "Alude a liberacao de recursos."
        )
        record = preprocess_record(row)
        self.assertIn("INDICACAO No , DE 2019", record["text"])
        self.assertIn("Alude a liberacao de recursos.", record["text"])
        self.assertNotIn("*CD", record["text"])
        self.assertGreaterEqual(record["preprocess_stats"]["signature_orphan_markers_removed"], 1)


class UlyssesTreeTests(unittest.TestCase):
    def test_lowercase_artigo_citation_does_not_make_structured_tree(self):
        tree = parse_document(
            row_for(
                "INDICACAO\n"
                "Com a publicacao da Resolucao, em seu\n"
                "artigo 32 o limite foi consolidado.\n"
                "Sala das Sessoes."
            )
        )
        self.assertFalse(tree.parser_stats["structured"])
        self.assertEqual([node.node_type for node in tree.walk()], ["root"])

    def test_project_with_articles_and_justificacao(self):
        tree = parse_document(
            row_for(
                "PROJETO DE LEI N. , DE 2024\n"
                "O Congresso Nacional decreta:\n"
                f"Art. 1{ORD} Fica criado o programa.\n"
                f"Art. 2{ORD} Esta Lei entra em vigor.\n"
                "JUSTIFICACAO\n"
                "A presente proposicao busca resolver o problema."
            )
        )
        node_types = [node.node_type for node in tree.walk()]
        self.assertTrue(tree.parser_stats["structured"])
        self.assertTrue(tree.parser_stats["has_justificacao"])
        self.assertEqual(node_types.count("article"), 2)
        self.assertIn("justificacao", node_types)

    def test_hierarchical_chunks_for_justificacao_and_articles(self):
        tree = parse_document(
            row_for(
                "PROJETO DE LEI N. , DE 2024\n"
                "O Congresso Nacional decreta:\n"
                f"Art. 1{ORD} O poder publico observara:\n"
                "I - transparencia;\n"
                "a) publicidade.\n"
                f"{SECTION} 1{ORD} O regulamento dispora sobre os prazos.\n"
                "JUSTIFICATIVA\n"
                "A medida e necessaria."
            )
        )
        chunks = list(iter_hierarchical_chunks(tree))
        counts = Counter((chunk["layer"], chunk["node_type"]) for chunk in chunks)
        self.assertEqual(counts[("document", "document")], 1)
        self.assertEqual(counts[("document_component", "main_text")], 1)
        self.assertEqual(counts[("document_component", "justificacao")], 1)
        self.assertEqual(counts[("basic_unit", "article")], 1)
        self.assertEqual(counts[("basic_unit_component", "caput")], 1)
        self.assertEqual(counts[("basic_unit_component", "paragraph")], 1)
        self.assertEqual(counts[("enumeration", "inciso")], 1)
        self.assertEqual(counts[("enumeration", "alinea")], 1)
        main_text = next(chunk for chunk in chunks if chunk["node_type"] == "main_text")
        self.assertNotIn("DOC 1/2024", main_text["text"])
        self.assertNotIn("O Congresso Nacional decreta", main_text["text"])
        alinea = next(chunk for chunk in chunks if chunk["node_type"] == "alinea")
        self.assertNotIn("[ DOC 1/2024", alinea["text"])
        self.assertNotIn("O Congresso Nacional decreta", alinea["text"])
        self.assertIn("PROJETO DE LEI", alinea["text"])
        self.assertIn(f"Art. 1{ORD}", alinea["text"])
        self.assertIn("I - transparencia", alinea["text"])

    def test_tree_jsonl_roundtrip_keeps_chunk_generation(self):
        tree = parse_document(
            row_for(
                "PROJETO DE LEI N. , DE 2024\n"
                f"Art. 1{ORD} Fica criado o programa.\n"
                "JUSTIFICATIVA\n"
                "A medida e necessaria."
            )
        )
        restored = tree_from_dict(tree.to_dict())
        chunks = list(iter_hierarchical_chunks(restored))
        self.assertTrue(any(chunk["node_type"] == "justificacao" for chunk in chunks))
        self.assertTrue(any(chunk["node_type"] == "article" for chunk in chunks))

    def test_unstructured_document_gets_single_deduplicated_document_chunk(self):
        tree = parse_document(row_for("REQUERIMENTO\nSolicita providencias."))
        chunks = list(iter_hierarchical_chunks(tree))
        self.assertEqual(
            [(chunk["layer"], chunk["node_type"]) for chunk in chunks],
            [("document", "document"), ("document_component", "main_text")],
        )


if __name__ == "__main__":
    unittest.main()
