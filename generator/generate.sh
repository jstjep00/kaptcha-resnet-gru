#!/usr/bin/env bash
# Generate kaptcha training images (water ripple, no border, 200x50 JPEG).
#
#   generator/generate.sh OUT_DIR COUNT [AVOID_DIR ...]
#
# Builds DatasetGenerator against the vendored kaptcha sources (generator/kaptcha,
# or KAPTCHA_SRC) and the jhlabs filters jar, which is downloaded from Maven
# Central once and checked against its published SHA-1. Needs a JDK 11+.
# JAVA_HOME selects the JDK; JAVA_OPTS can pass -Dkaptcha.* settings.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
KAPTCHA_SRC="${KAPTCHA_SRC:-$here/kaptcha}"
bin="${JAVA_HOME:+$JAVA_HOME/bin/}"

jar="$here/lib/filters-2.0.235.jar"
jar_url="https://repo1.maven.org/maven2/com/jhlabs/filters/2.0.235/filters-2.0.235.jar"
jar_sha1="af6a2dfefef70f1ab2d7a8d1f8173f67e276b3f4"

if [ ! -f "$jar" ]; then
    mkdir -p "$here/lib"
    curl -fsSL -o "$jar.part" "$jar_url"
    echo "$jar_sha1  $jar.part" | sha1sum -c --quiet -
    mv "$jar.part" "$jar"
fi

build="$here/build"
if [ ! -f "$build/DatasetGenerator.class" ] || [ "$here/DatasetGenerator.java" -nt "$build/DatasetGenerator.class" ]; then
    rm -rf "$build"
    mkdir -p "$build"
    # javac @files split on spaces unless each path is quoted
    { find "$KAPTCHA_SRC" -name '*.java'; echo "$here/DatasetGenerator.java"; } \
        | sed 's/.*/"&"/' > "$build/sources.txt"
    "${bin}javac" -nowarn -d "$build" -cp "$jar" "@$build/sources.txt"
fi

# shellcheck disable=SC2086  # JAVA_OPTS is a list of flags
exec "${bin}java" -Djava.awt.headless=true ${JAVA_OPTS:-} -cp "$build:$jar" DatasetGenerator "$@"
