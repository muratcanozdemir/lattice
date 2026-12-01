# Changelog

## [0.4.0](https://github.com/muratcanozdemir/lattice/compare/v0.3.0...v0.4.0) (2026-12-01)


### ⚠ BREAKING CHANGES

* **snapshot:** write_snapshot raises ValueError for a naive timestamp (it was labelled UTC whatever it meant) and FileExistsError for a timestamp that already has a snapshot.

### Features

* register in Murat's software catalog, add standalone LICENSE ([9042c04](https://github.com/muratcanozdemir/lattice/commit/9042c049f401c9546d7a7dd473ac1741b4a45d2f))


### Bug Fixes

* **client:** fail malformed responses and bad settings with clear errors ([8a84d05](https://github.com/muratcanozdemir/lattice/commit/8a84d05debabc0bc521ad71bbe7b4553391548ff))
* **client:** treat null response content as empty text ([78baefb](https://github.com/muratcanozdemir/lattice/commit/78baefbae667c3d360ca77213402b0e95ba9cd63))
* **extract:** accept any-case json fences, reject negative retries ([6e7790b](https://github.com/muratcanozdemir/lattice/commit/6e7790b3d60f69a30eae5f23d36067ecd52a87c7))
* **polars_ext:** skip null rows and check the prompt template up front ([b146cc4](https://github.com/muratcanozdemir/lattice/commit/b146cc4fd2473382a78ede55454acfc6382ebf18))
* **sim_join:** build approximate index single-threaded for repeatable results ([#38](https://github.com/muratcanozdemir/lattice/issues/38)) ([7e32e74](https://github.com/muratcanozdemir/lattice/commit/7e32e74dddf78ba4c83b78a65f4cdf48f7049b0b))
* **sim_join:** stable tie order, input checks, no silent column overwrites ([21b6ac1](https://github.com/muratcanozdemir/lattice/commit/21b6ac18a150de4559cbcab57c9894037749e21c))
* **snapshot:** never overwrite a snapshot or write outside root ([05cbeba](https://github.com/muratcanozdemir/lattice/commit/05cbebaed4289e5d644773ca34ddb4f9cb14bee3))


### Documentation

* list numpy and usearch among the hard dependencies ([4b7e4bd](https://github.com/muratcanozdemir/lattice/commit/4b7e4bd6ac0bf90ffde3250fd2ab459c1f87cd1a))
