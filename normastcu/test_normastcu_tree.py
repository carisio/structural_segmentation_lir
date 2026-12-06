from collections import Counter
import unittest

from normastcu_tree import iter_hierarchical_chunks, parse_document, parse_marker


ORD = "\u00ba"
DEG = "\u00b0"


def row_for(paragraphs, **overrides):
    if isinstance(paragraphs, str):
        html = paragraphs
    else:
        html = "<html><body>" + "".join(f"<p>{item}</p>" for item in paragraphs) + "</body></html>"
    row = {
        "KEY": "NORMA-TESTE",
        "UNIDADEBASICAAUTORA": "[TESTE]",
        "ORIGEM": "[TESTE]",
        "NUMNORMA": "1",
        "ANONORMA": "2024",
        "TIPONORMA": "Portaria",
        "TITULO": "Portaria TESTE n\u00b0 1/2024",
        "ASSUNTO": "Assunto da norma",
        "TEXTONORMA": html,
        "DATAINICIOVIGENCIA": "",
        "DATAFIMVIGENCIA": "",
        "SITUACAO": "Vigente",
        "TEMA": "",
        "TAGSVCE": "",
        "NORMARELACIONADA": "",
    }
    row.update(overrides)
    return row


class ArticleMarkerTests(unittest.TestCase):
    def test_article_variants_are_normalized(self):
        cases = [
            f"Art. 1{ORD} Texto",
            f"Art 1{ORD} Texto",
            f"Art.1{ORD} Texto",
            f"Art. 1{DEG} Texto",
            "Art. 1o Texto",
            "Art. 1.o Texto",
            f"Art. 1{ORD}-Texto",
            f"Art. 1{ORD}-. Texto",
            f"A r t. 1{ORD} Texto",
        ]
        for case in cases:
            with self.subTest(case=case):
                marker = parse_marker(case)
                self.assertIsNotNone(marker)
                self.assertEqual(marker.node_type, "article")
                self.assertEqual(marker.label, f"Art. 1{ORD}")
                self.assertEqual(marker.body, "Texto")

    def test_inline_citation_does_not_create_article(self):
        marker = parse_marker(f"nos termos do art. 3{ORD} da Lei 8.112/1990")
        self.assertIsNone(marker)


class DocumentTreeTests(unittest.TestCase):
    def test_document_without_article_becomes_root_only(self):
        tree = parse_document(
            row_for(["CONCEDER PENS\u00c3O tempor\u00e1ria com fundamento em lei."])
        )
        self.assertFalse(tree.parser_stats["structured"])
        self.assertEqual(tree.root.children, [])
        self.assertIn("CONCEDER", tree.root.text)

    def test_collapsed_resolve_block_splits_articles(self):
        tree = parse_document(
            row_for(
                [
                    f"O PRESIDENTE resolve: Art. 1{ORD} Fica criado nos termos do art. 5{ORD} da Lei. Art. 2{ORD} Esta Portaria entra em vigor."
                ]
            )
        )
        articles = [node for node in tree.walk(node_types=["article"])]
        self.assertTrue(tree.parser_stats["structured"])
        self.assertEqual([node.label for node in articles], [f"Art. 1{ORD}", f"Art. 2{ORD}"])
        self.assertGreaterEqual(tree.parser_stats["collapsed_splits"], 1)

    def test_optional_headings_become_article_ancestors(self):
        tree = parse_document(
            row_for(
                [
                    "CAP\u00cdTULO I",
                    "DISPOSI\u00c7\u00d5ES GERAIS",
                    "Se\u00e7\u00e3o I Da organiza\u00e7\u00e3o",
                    f"Art. 1{ORD} O procedimento fica definido.",
                ]
            )
        )
        article = next(tree.walk(node_types=["article"]))
        ancestor_types = [node.node_type for node in tree.ancestors(article)]
        self.assertIn("chapter", ancestor_types)
        self.assertIn("section", ancestor_types)

    def test_article_can_attach_directly_to_root(self):
        tree = parse_document(row_for([f"Art. 1{ORD} Texto direto."]))
        article = next(tree.walk(node_types=["article"]))
        self.assertIs(article.parent, tree.root)

    def test_isolation_does_not_trim_normal_self_citation(self):
        tree = parse_document(
            row_for(
                [
                    f"Art. 1{ORD} O anexo da Portaria-TESTE n{DEG} 1/2024 passa a vigorar.",
                    "Publicado no BTCU Especial n\u00b0 106.",
                    f"Art. 2{ORD} Esta Portaria entra em vigor.",
                ]
            )
        )
        articles = [node for node in tree.walk(node_types=["article"])]
        self.assertFalse(tree.parser_stats["isolated"])
        self.assertEqual(len(articles), 2)

    def test_isolation_rejects_cut_that_would_drop_articles(self):
        tree = parse_document(
            row_for(
                [
                    f"Art. 1{ORD} Texto preservado.",
                    "BOLETIM DO TRIBUNAL DE CONTAS DA UNIAO",
                    "PORTARIA-TESTE N\u00ba 1, DE 1 DE JANEIRO DE 2024",
                    "Rodape sem artigo.",
                ]
            )
        )
        articles = [node for node in tree.walk(node_types=["article"])]
        self.assertFalse(tree.parser_stats["isolated"])
        self.assertTrue(tree.parser_stats["isolation_rejected"])
        self.assertEqual(len(articles), 1)

    def test_legal_children_and_extraction_modes(self):
        tree = parse_document(
            row_for(
                [
                    f"Art. 1{ORD} Caput do artigo.",
                    f"{chr(0x00A7)}1{ORD} Par\u00e1grafo.",
                    "I - Inciso.",
                    "a) Al\u00ednea.",
                    "1. Item.",
                    "40.000",
                ]
            )
        )
        article = next(tree.walk(node_types=["article"]))
        paragraph = next(tree.walk(node_types=["paragraph"]))
        inciso = next(tree.walk(node_types=["inciso"]))
        alinea = next(tree.walk(node_types=["alinea"]))
        item = next(tree.walk(node_types=["item"]))

        self.assertIs(paragraph.parent, article)
        self.assertIs(inciso.parent, paragraph)
        self.assertIs(alinea.parent, inciso)
        self.assertIs(item.parent, alinea)
        self.assertIn("40.000", tree.own_text(item))

        article_only = tree.extract(article, include_children=False, include_ancestors=True)
        article_branch = tree.extract(article, include_children=True, include_ancestors=True)
        self.assertIn("Portaria TESTE", article_only)
        self.assertIn("Caput do artigo", article_only)
        self.assertNotIn("Inciso.", article_only)
        self.assertIn("Inciso.", article_branch)
        self.assertIn("Al\u00ednea.", article_branch)


class HierarchicalChunkTests(unittest.TestCase):
    def test_hierarchical_chunks_cover_all_paper_layers(self):
        tree = parse_document(
            row_for(
                [
                    "CAP\u00cdTULO I DISPOSI\u00c7\u00d5ES GERAIS",
                    f"Art. 1{ORD} Caput do artigo primeiro:",
                    "I - primeiro inciso;",
                    "a) primeira al\u00ednea;",
                    "1. primeiro item.",
                    "Par\u00e1grafo \u00fanico. Par\u00e1grafo do artigo.",
                    "I - inciso do par\u00e1grafo.",
                    f"Art. 2{ORD} Caput do segundo artigo.",
                ]
            )
        )
        chunks = list(iter_hierarchical_chunks(tree))
        counts = Counter(chunk["layer"] for chunk in chunks)
        self.assertEqual(counts["document"], 1)
        self.assertEqual(counts["document_component"], 1)
        self.assertEqual(counts["basic_unit_hierarchy"], 1)
        self.assertEqual(counts["basic_unit"], 2)
        self.assertEqual(counts["basic_unit_component"], 3)
        self.assertEqual(counts["enumeration"], 4)

        by_type = Counter(chunk["node_type"] for chunk in chunks)
        self.assertEqual(by_type["caput"], 2)
        self.assertEqual(by_type["paragraph"], 1)
        self.assertEqual(by_type["inciso"], 2)
        self.assertEqual(by_type["alinea"], 1)
        self.assertEqual(by_type["item"], 1)

    def test_enumeration_chunk_contains_superior_context(self):
        tree = parse_document(
            row_for(
                [
                    f"Art. 1{ORD} A administra\u00e7\u00e3o observar\u00e1:",
                    "I - legalidade;",
                    "a) publicidade;",
                    "1. transpar\u00eancia ativa.",
                ]
            )
        )
        chunks = list(iter_hierarchical_chunks(tree))
        item_chunk = next(chunk for chunk in chunks if chunk["node_type"] == "item")
        self.assertEqual(item_chunk["layer"], "enumeration")
        self.assertIn("Art. 1\u00ba A administra\u00e7\u00e3o observar\u00e1:", item_chunk["text"])
        self.assertIn("I - legalidade;", item_chunk["text"])
        self.assertIn("a) publicidade;", item_chunk["text"])
        self.assertIn("1. transpar\u00eancia ativa.", item_chunk["text"])

    def test_unstructured_document_still_gets_document_chunks(self):
        tree = parse_document(row_for(["CONCEDER APOSENTADORIA ao servidor."]))
        chunks = list(iter_hierarchical_chunks(tree))
        self.assertEqual([chunk["layer"] for chunk in chunks], ["document", "document_component"])
        self.assertTrue(all(chunk["doc_key"] == "NORMA-TESTE" for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
