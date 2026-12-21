-- BM25 for the lexical half of hybrid retrieval: document frequency per lexeme and
-- corpus size per owner, maintained in the same transaction as ingestion. A chunk's
-- length is length(tsv), its number of distinct lexemes.
CREATE TABLE knowledge_terms (
    owner_id text NOT NULL,
    lexeme text NOT NULL,
    df integer NOT NULL,
    PRIMARY KEY (owner_id, lexeme)
);
CREATE TABLE knowledge_stats (
    owner_id text PRIMARY KEY,
    chunks bigint NOT NULL,
    lexemes bigint NOT NULL
);
INSERT INTO knowledge_terms
    SELECT owner_id, lexeme, count(*) FROM knowledge_chunks, unnest(tsv) GROUP BY owner_id, lexeme;
INSERT INTO knowledge_stats
    SELECT owner_id, count(*), sum(length(tsv)) FROM knowledge_chunks GROUP BY owner_id;
