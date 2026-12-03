.PHONY: cpp test-cpp test index index-offline demo
cpp:
	cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build -j
test-cpp: cpp
	./cpp/build/mineops_tests
index:                 # real embeddings (bge-small) over data/raw_docs
	python -m ai_engine.rag.build_index --docs data/raw_docs --out data/index
index-offline:         # TF-IDF/SVD fallback, no model download
	python -m ai_engine.rag.build_index --docs data/raw_docs --out data/index --embedder tfidf-svd
test: cpp
	python -m pytest ai_engine/tests -q
demo: cpp
	python -m ai_engine.demo all
