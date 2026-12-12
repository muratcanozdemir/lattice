# Changelog

## [0.2.1](https://github.com/muratcanozdemir/lattice/compare/v0.2.0...v0.2.1) (2026-12-12)


### Documentation

* fix stray backslashes in table cells ([3c80f2b](https://github.com/muratcanozdemir/lattice/commit/3c80f2b6a3cdc960dd844b805846eae20a7abb63))
* fix stray backslashes in table cells ([6b9cd2b](https://github.com/muratcanozdemir/lattice/commit/6b9cd2b910f761ee5cb69ae97281451c1ecf4d5e))
* use the shared project-site theme ([c1c90de](https://github.com/muratcanozdemir/lattice/commit/c1c90de8bca8a2a87b69b30dfd14eb388a9a1f01))
* use the shared project-site theme ([7e15053](https://github.com/muratcanozdemir/lattice/commit/7e1505367f9af7df9936374a2e22dc3bbd1a2a8f))
* use version placeholders in the release commands ([f14fc5e](https://github.com/muratcanozdemir/lattice/commit/f14fc5e5764a473d703803f4c68ca39f1c7764d4))
* use version placeholders in the release commands ([3692be9](https://github.com/muratcanozdemir/lattice/commit/3692be934f0f06a8d05299b6ad75112d4f79643d))

## [0.2.0](https://github.com/muratcanozdemir/lattice/compare/v0.1.0...v0.2.0) (2026-12-01)


### Features

* **client:** embeddings with aembed() and semantic_embed() ([31508e5](https://github.com/muratcanozdemir/lattice/commit/31508e534cbf91f2f9bbbf1c3a3287a69d63a088))
* **client:** learn the token estimate from reported usage ([31508e5](https://github.com/muratcanozdemir/lattice/commit/31508e534cbf91f2f9bbbf1c3a3287a69d63a088))
* **polars_ext:** ask the model once per distinct text ([31508e5](https://github.com/muratcanozdemir/lattice/commit/31508e534cbf91f2f9bbbf1c3a3287a69d63a088))
* **polars_ext:** map nested schemas to nested Polars types ([31508e5](https://github.com/muratcanozdemir/lattice/commit/31508e534cbf91f2f9bbbf1c3a3287a69d63a088))


### Documentation

* **changelog:** say what 0.1.0's vague entries changed ([4ddd686](https://github.com/muratcanozdemir/lattice/commit/4ddd686f4505376e291994cd91e6e216499921d6))
* give prices per 1K tokens, not per million ([d4550d4](https://github.com/muratcanozdemir/lattice/commit/d4550d4aecf5cf57b7d86e19c7e74376e70196c9))
* publish the docs to GitHub Pages ([ff5ca30](https://github.com/muratcanozdemir/lattice/commit/ff5ca307dbe29e9223a11a0262ce4c6ac7225717))

## 0.1.0 (2026-12-01)


### ⚠ BREAKING CHANGES

* **snapshot:** write_snapshot raises ValueError for a naive timestamp (it was labelled UTC whatever it meant) and FileExistsError for a timestamp that already has a snapshot.

### Features

* **client:** honour Retry-After on 429 and 5xx responses ([53a1619](https://github.com/muratcanozdemir/lattice/commit/53a16194fda38eb5fbc6d6e251efe9062d115c23))
* log retries, rate-limit waits and batch outcomes ([1a7b1f6](https://github.com/muratcanozdemir/lattice/commit/1a7b1f6f15d0248bcce4885c55cf0efc933f665d))
* **release:** publish to PyPI as lattice-polars ([37fcf02](https://github.com/muratcanozdemir/lattice/commit/37fcf020b64e44e606e0adb5a806a74987e2311d))
* **sim_join:** expose HNSW connectivity and expansion settings ([2542ae9](https://github.com/muratcanozdemir/lattice/commit/2542ae94c94c208223313ee239f962cab5726de9))


### Bug Fixes

* **client:** count every retry against rpm; refund tpm for failed calls ([9e9be3c](https://github.com/muratcanozdemir/lattice/commit/9e9be3c08f90db8bd2961a7048bb2c7d16962c19))
* **client:** fail malformed responses and bad settings with clear errors ([8a84d05](https://github.com/muratcanozdemir/lattice/commit/8a84d05debabc0bc521ad71bbe7b4553391548ff))
* **client:** refund tokens on cancellation; accept any message mappings ([30f2a5b](https://github.com/muratcanozdemir/lattice/commit/30f2a5b7fc118dd7d6d5ae50d6d140d8febf2d9a))
* **client:** reuse one client across event loops ([5ed91e0](https://github.com/muratcanozdemir/lattice/commit/5ed91e0dcb7589ce23143b2298003e018325adc0))
* **client:** treat null response content as empty text ([78baefb](https://github.com/muratcanozdemir/lattice/commit/78baefbae667c3d360ca77213402b0e95ba9cd63))
* **client:** accept a message whose content is null, and a response whose usage is null ([720336f](https://github.com/muratcanozdemir/lattice/commit/720336f37a57b9c53a25396b2753562763f48bb0))
* **extract:** accept any-case json fences, reject negative retries ([6e7790b](https://github.com/muratcanozdemir/lattice/commit/6e7790b3d60f69a30eae5f23d36067ecd52a87c7))
* **packaging:** stop publishing test tooling as an installable "dev" extra ([720336f](https://github.com/muratcanozdemir/lattice/commit/720336f37a57b9c53a25396b2753562763f48bb0))
* **packaging:** ship py.typed and keep the sdist to source and tests ([573b742](https://github.com/muratcanozdemir/lattice/commit/573b742283a453111573fb2b259c22ec0db3b3cd))
* **polars_ext:** let rows already in flight finish when one fails under FailureMode.RAISE ([720336f](https://github.com/muratcanozdemir/lattice/commit/720336f37a57b9c53a25396b2753562763f48bb0))
* **polars_ext:** bounded worker pool; stop starting rows after a failure ([4b28a42](https://github.com/muratcanozdemir/lattice/commit/4b28a42335e8e2f38c896a1e4c2b6ff176c51f89))
* **polars_ext:** skip null rows and check the prompt template up front ([b146cc4](https://github.com/muratcanozdemir/lattice/commit/b146cc4fd2473382a78ede55454acfc6382ebf18))
* **release:** flatten downloaded artifacts before the gh-release glob ([74cb74f](https://github.com/muratcanozdemir/lattice/commit/74cb74fb99ba4c80b52debf2c68d421e10f4ca87))
* **sim_join:** reject a negative chunk_size instead of returning an empty result ([720336f](https://github.com/muratcanozdemir/lattice/commit/720336f37a57b9c53a25396b2753562763f48bb0))
* **sim_join:** build approximate index single-threaded for repeatable results ([#38](https://github.com/muratcanozdemir/lattice/issues/38)) ([7e32e74](https://github.com/muratcanozdemir/lattice/commit/7e32e74dddf78ba4c83b78a65f4cdf48f7049b0b))
* **sim_join:** stable tie order, input checks, no silent column overwrites ([21b6ac1](https://github.com/muratcanozdemir/lattice/commit/21b6ac18a150de4559cbcab57c9894037749e21c))
* **snapshot:** never overwrite a snapshot or write outside root ([05cbeba](https://github.com/muratcanozdemir/lattice/commit/05cbebaed4289e5d644773ca34ddb4f9cb14bee3))
* **snapshot:** write snapshots and the manifest atomically ([eae0273](https://github.com/muratcanozdemir/lattice/commit/eae02731dac0ed41867197cb8532d744e39c9e50))


### Performance Improvements

* **sim_join:** assemble the output by gathering rows, not per-row dicts ([1cb30c4](https://github.com/muratcanozdemir/lattice/commit/1cb30c4ddc837ea77ef1b104d942a2bb955bc286))


### Documentation

* a documentation site, runnable examples, and tests that run both ([20db194](https://github.com/muratcanozdemir/lattice/commit/20db194078e8f83a3a91bdd758ff7a5ed026de6a))
* document the whole library, and run every README example in CI ([4112f84](https://github.com/muratcanozdemir/lattice/commit/4112f845cf9bd8b7dd47b805f3e3df7e424f8093))
* list numpy and usearch among the hard dependencies ([4b7e4bd](https://github.com/muratcanozdemir/lattice/commit/4b7e4bd6ac0bf90ffde3250fd2ab459c1f87cd1a))
