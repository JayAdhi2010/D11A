import os
import re
import tempfile
import certifi
import requests
import streamlit as st
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_neo4j import GraphCypherQAChain, Neo4jGraph
from langchain_openai import ChatOpenAI
from pypdf import PdfReader

load_dotenv(override=True)

DEFAULT_URL = (
    "https://agritech.tnau.ac.in/agricultural_engineering/"
    "agriengg_govt_schemes.html#scheme1"
)

SCHEME_PATTERN = re.compile(
    r"(?im)^(?:SCHEME\s*(?:NO\.?|#)?\s*\d+|Scheme\s*(?:No\.?|#)?\s*\d+)\b"
)

ALLOWED_NODES = [
    "Scheme",
    "Department",
    "District",
    "Subsidy",
    "Eligibility",
    "Officer",
    "Activity",
]

ALLOWED_RELATIONSHIPS = [
    "ADMINISTERED_BY",
    "COVERS_DISTRICT",
    "OFFERS_SUBSIDY",
    "HAS_ELIGIBILITY",
    "INCLUDES_ACTIVITY",
    "MANAGED_BY",
]


def clean_env(name: str, fallback: str = "") -> str:
    return (os.getenv(name) or fallback).strip("'\" \n\r\t")


def normalize_dataset(tag: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_-]+", "_", (tag or "agri").strip().lower())
    return cleaned.strip("_") or "agri"


def fetch_and_clean_url(url: str) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (compatible; TNAU-KG-RAG/1.0)"}
    resp = requests.get(url, headers=headers, timeout=30, verify=certifi.where())
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    text = soup.get_text("\n")
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def extract_pdf_text(uploaded_files) -> list[tuple[str, str]]:
    extracted: list[tuple[str, str]] = []
    for file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file.getbuffer())
            tmp_path = tmp.name
        try:
            reader = PdfReader(tmp_path)
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n".join(
                re.sub(r"\s+", " ", line).strip()
                for block in pages
                for line in block.splitlines()
                if line.strip()
            )
            extracted.append((file.name, text))
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    return extracted


def split_documents(
    source_label: str, text: str, max_chars: int = 3500
) -> list[Document]:
    matches = list(SCHEME_PATTERN.finditer(text))
    docs: list[Document] = []

    if len(matches) >= 2:
        for idx, match in enumerate(matches):
            start = match.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            chunk = text[start:end].strip()
            if len(chunk) >= 40:
                docs.append(
                    Document(
                        page_content=chunk,
                        metadata={"source": source_label, "chunk": idx + 1},
                    )
                )
        return docs

    buffer = ""
    chunk_idx = 1
    for para in text.split("\n"):
        if len(buffer) + len(para) + 1 <= max_chars:
            buffer = f"{buffer}\n{para}".strip()
        else:
            if buffer:
                docs.append(
                    Document(
                        page_content=buffer,
                        metadata={"source": source_label, "chunk": chunk_idx},
                    )
                )
                chunk_idx += 1
            buffer = para
    if buffer:
        docs.append(
            Document(
                page_content=buffer,
                metadata={"source": source_label, "chunk": chunk_idx},
            )
        )
    return docs


def _sanitize_label(label: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", label or "Entity")
    return cleaned if cleaned and cleaned[0].isalpha() else f"N_{cleaned}"


def _sanitize_rel_type(rel_type: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", (rel_type or "RELATED_TO").upper())
    return cleaned if cleaned and cleaned[0].isalpha() else f"R_{cleaned}"


def write_graph_documents_no_apoc(
    graph: Neo4jGraph,
    graph_documents,
    source_docs: list[Document],
    dataset: str = "agri",
    base_entity_label: bool = False,
) -> tuple[int, int]:
    node_count = 0
    rel_count = 0

    for idx, gdoc in enumerate(graph_documents):
        source_name = (
            source_docs[idx].metadata.get("source", "")
            if idx < len(source_docs)
            else ""
        )

        nodes_by_label: dict[str, list[dict]] = {}
        for node in gdoc.nodes:
            primary_label = _sanitize_label(node.type)
            props = dict(node.properties or {})
            props.setdefault("name", str(node.id))
            props["dataset"] = dataset
            if source_name:
                props["source"] = source_name
            nodes_by_label.setdefault(primary_label, []).append(
                {"id": str(node.id), "props": props}
            )

        for label, rows in nodes_by_label.items():
            cypher = (
                "UNWIND $rows AS row\n"
                "MERGE (n {id: row.id, dataset: $dataset})\n"
                + ("SET n:__Entity__\n" if base_entity_label else "")
                + f"SET n:`{label}`\n"
                "SET n += row.props"
            )
            graph.query(cypher, params={"rows": rows, "dataset": dataset})
            node_count += len(rows)

        rels_by_type: dict[str, list[dict]] = {}
        for rel in gdoc.relationships:
            rel_type = _sanitize_rel_type(rel.type)
            rel_props = dict(rel.properties or {})
            rel_props["dataset"] = dataset
            if source_name:
                rel_props["source"] = source_name
            rels_by_type.setdefault(rel_type, []).append(
                {
                    "source_id": str(rel.source.id),
                    "target_id": str(rel.target.id),
                    "props": rel_props,
                }
            )

        for rel_type, rows in rels_by_type.items():
            cypher = (
                "UNWIND $rows AS row\n"
                "MATCH (s {id: row.source_id, dataset: $dataset}), "
                "(t {id: row.target_id, dataset: $dataset})\n"
                f"MERGE (s)-[r:`{rel_type}`]->(t)\n"
                "SET r += row.props"
            )
            graph.query(cypher, params={"rows": rows, "dataset": dataset})
            rel_count += len(rows)

    return node_count, rel_count


def populate_schema_without_apoc(graph: Neo4jGraph, dataset: str) -> None:
    labels = [
        row["label"]
        for row in graph.query("CALL db.labels() YIELD label RETURN label")
    ]
    rel_types = [
        row["relationshipType"]
        for row in graph.query(
            "CALL db.relationshipTypes() YIELD relationshipType "
            "RETURN relationshipType"
        )
    ]
    graph.schema = (
        f"Logical dataset filter: every node and relationship has property "
        f"dataset = '{dataset}'.\n"
        f"Node labels: {', '.join(labels)}\n"
        f"Relationship types: {', '.join(rel_types)}"
    )


def connect_graph(
    uri: str, username: str, password: str, database: str
) -> Neo4jGraph:
    return Neo4jGraph(
        url=uri,
        username=username,
        password=password,
        database=database or "neo4j",
        refresh_schema=False,
        enhanced_schema=False,
    )


def ingest_docs_to_neo4j(
    graph: Neo4jGraph,
    docs: list[Document],
    api_key: str,
    extractor_model: str,
    dataset: str,
    base_entity_label: bool,
) -> tuple[int, int, int]:
    extractor_llm = ChatOpenAI(
        model=extractor_model,
        api_key=api_key,
        temperature=0,
    )
    transformer = LLMGraphTransformer(
        llm=extractor_llm,
        allowed_nodes=ALLOWED_NODES,
        allowed_relationships=ALLOWED_RELATIONSHIPS,
    )
    graph_documents = transformer.convert_to_graph_documents(docs)
    nodes_written, rels_written = write_graph_documents_no_apoc(
        graph=graph,
        graph_documents=graph_documents,
        source_docs=docs,
        dataset=dataset,
        base_entity_label=base_entity_label,
    )
    populate_schema_without_apoc(graph, dataset)
    return len(graph_documents), nodes_written, rels_written


def run_qa(
    graph: Neo4jGraph,
    question: str,
    api_key: str,
    qa_model: str,
    dataset: str,
):
    populate_schema_without_apoc(graph, dataset)
    qa_llm = ChatOpenAI(
        model=qa_model,
        api_key=api_key,
        temperature=1,
    )
    cypher_prompt = ChatPromptTemplate.from_template(
        "Given the Neo4j schema below, write a read-only Cypher query to answer "
        "the question. ALWAYS restrict matched nodes and relationships to "
        "dataset = '{dataset}' (for example: WHERE n.dataset = '{dataset}'). "
        "Return only the Cypher query without markdown fences.\n"
        "Schema:\n{schema}\n\nQuestion: {question}"
    )
    chain = GraphCypherQAChain.from_llm(
        llm=qa_llm,
        graph=graph,
        cypher_prompt=cypher_prompt,
        return_intermediate_steps=True,
        verbose=False,
        allow_dangerous_requests=True,
    )
    return chain.invoke({"query": question, "dataset": dataset})


def get_dataset_stats(graph: Neo4jGraph, dataset: str) -> tuple[int, int]:
    node_res = graph.query(
        "MATCH (n {dataset: $dataset}) RETURN count(n) AS cnt",
        params={"dataset": dataset},
    )
    rel_res = graph.query(
        "MATCH ()-[r {dataset: $dataset}]->() RETURN count(r) AS cnt",
        params={"dataset": dataset},
    )
    n_cnt = node_res[0]["cnt"] if node_res else 0
    r_cnt = rel_res[0]["cnt"] if rel_res else 0
    return n_cnt, r_cnt


st.set_page_config(page_title="Agri KG-RAG", layout="wide")
st.title("Agri Knowledge Graph RAG (Neo4j + Streamlit)")

with st.sidebar:
    st.header("Neo4j & Model Settings")
    neo4j_uri = st.text_input("NEO4J_URI", value=clean_env("NEO4J_URI"))
    neo4j_user = st.text_input(
        "NEO4J_USERNAME", value=clean_env("NEO4J_USERNAME", "neo4j")
    )
    neo4j_password = st.text_input(
        "NEO4J_PASSWORD", value=clean_env("NEO4J_PASSWORD"), type="password"
    )
    neo4j_db = st.text_input(
        "Database (Community/Free = neo4j)",
        value=clean_env("NEO4J_DATABASE", "neo4j"),
    )
    dataset_tag = normalize_dataset(
        st.text_input("Logical Dataset Tag", value="agri")
    )
    api_key = st.text_input(
        "OPENAI_API_KEY", value=clean_env("OPENAI_API_KEY"), type="password"
    )
    extractor_model = st.text_input("Extractor Model", value="gpt-4o-mini")
    qa_model = st.text_input("QA Model", value="gpt-6-luna")
    base_entity_label = st.checkbox(
        "Add __Entity__ label (off = cleaner colors)", value=False
    )

source_mode = st.radio(
    "Choose Knowledge Source",
    ["Website URL", "Upload PDF(s)"],
    horizontal=True,
)

if source_mode == "Website URL":
    url = st.text_input("Website URL", value=DEFAULT_URL)
    if st.button("Load & Ingest URL", type="primary"):
        if not api_key:
            st.error("Missing OPENAI_API_KEY.")
        else:
            with st.spinner("Fetching page and building knowledge graph..."):
                raw_text = fetch_and_clean_url(url)
                docs = split_documents(url, raw_text)
                graph = connect_graph(
                    neo4j_uri, neo4j_user, neo4j_password, neo4j_db
                )
                gdoc_count, n_cnt, r_cnt = ingest_docs_to_neo4j(
                    graph=graph,
                    docs=docs,
                    api_key=api_key,
                    extractor_model=extractor_model,
                    dataset=dataset_tag,
                    base_entity_label=base_entity_label,
                )
            st.success(
                f"Ingested {gdoc_count} chunks ({n_cnt} nodes, {r_cnt} rels) "
                f"into db='{neo4j_db}' with dataset='{dataset_tag}'."
            )
else:
    uploaded_pdfs = st.file_uploader(
        "Upload one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if st.button("Extract & Ingest PDF(s)", type="primary"):
        if not api_key:
            st.error("Missing OPENAI_API_KEY.")
        elif not uploaded_pdfs:
            st.warning("Please upload at least one PDF.")
        else:
            with st.spinner("Extracting PDFs and building knowledge graph..."):
                docs = []
                for fname, text in extract_pdf_text(uploaded_pdfs):
                    docs.extend(split_documents(fname, text))
                graph = connect_graph(
                    neo4j_uri, neo4j_user, neo4j_password, neo4j_db
                )
                gdoc_count, n_cnt, r_cnt = ingest_docs_to_neo4j(
                    graph=graph,
                    docs=docs,
                    api_key=api_key,
                    extractor_model=extractor_model,
                    dataset=dataset_tag,
                    base_entity_label=base_entity_label,
                )
            st.success(
                f"Ingested {gdoc_count} chunks from {len(uploaded_pdfs)} PDF(s) "
                f"({n_cnt} nodes, {r_cnt} rels) into db='{neo4j_db}' "
                f"with dataset='{dataset_tag}'."
            )

if st.button("Preview Dataset Counts"):
    graph = connect_graph(neo4j_uri, neo4j_user, neo4j_password, neo4j_db)
    n_total, r_total = get_dataset_stats(graph, dataset_tag)
    st.info(
        f"Database '{neo4j_db}' | dataset='{dataset_tag}': "
        f"{n_total} nodes, {r_total} relationships."
    )

st.divider()
st.subheader("Ask Questions Against the Graph")
question = st.text_input(
    "Question",
    value=(
        "Which schemes cover soil and water conservation or subsidies, "
        "and which districts or officers are linked to them?"
    ),
)

if st.button("Run Graph Q&A"):
    if not api_key:
        st.error("Missing OPENAI_API_KEY.")
    else:
        with st.spinner(
            f"Querying db='{neo4j_db}' (dataset='{dataset_tag}')..."
        ):
            graph = connect_graph(
                neo4j_uri, neo4j_user, neo4j_password, neo4j_db
            )
            response = run_qa(
                graph=graph,
                question=question,
                api_key=api_key,
                qa_model=qa_model,
                dataset=dataset_tag,
            )
        st.write("### Answer")
        st.write(response["result"])
        with st.expander("Generated Cypher & Context"):
            st.json(response.get("intermediate_steps", []))
