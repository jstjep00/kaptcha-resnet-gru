# Vendored kaptcha

`io/nuvo/kaptcha/` is copied unchanged from
[nuvo-io/kaptcha](https://github.com/nuvo-io/kaptcha) at commit
`f13d063834aeb1936d4e72d8a83500402ae44186`, a fork of Google's
[kaptcha](https://code.google.com/archive/p/kaptcha/) by Jon Scott Stevens.
It is licensed under the Apache License 2.0 (see `LICENSE` in this folder).

`generate.sh` compiles it together with `DatasetGenerator.java`; the only other
dependency is the jhlabs filters jar (`com.jhlabs:filters:2.0.235`) from Maven Central.
