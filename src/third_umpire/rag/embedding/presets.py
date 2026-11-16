"""Known instruction prefixes per embedding model (from each model's card).

Using a model without the prefixes it was trained with quietly lowers its scores,
which would make an embedding comparison unfair. Models not listed need none.
"""

ARCTIC_QUERY = "Represent this sentence for searching relevant passages: "

PREFIXES: dict[str, tuple[str, str]] = {  # model -> (query prefix, document prefix)
    "nomic-ai/nomic-embed-text-v1.5": ("search_query: ", "search_document: "),
    "nomic-ai/nomic-embed-text-v1.5-Q": ("search_query: ", "search_document: "),
    "snowflake/snowflake-arctic-embed-xs": (ARCTIC_QUERY, ""),
    "snowflake/snowflake-arctic-embed-s": (ARCTIC_QUERY, ""),
    "snowflake/snowflake-arctic-embed-m": (ARCTIC_QUERY, ""),
    "snowflake/snowflake-arctic-embed-m-long": (ARCTIC_QUERY, ""),
}
