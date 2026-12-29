load("//tools/workspace:github.bzl", "github_archive")

def soplex_internal_repository(
        name,
        mirrors = None):
    github_archive(
        name = name,
        repository = "scipopt/soplex",
        upgrade_type = "release",
        commit = "v8.1.1",
        sha256 = "a92cab8330f3fef1e393da6b430254d8e447295fa2b62e1c18f0481777b270d0",  # noqa
        build_file = ":package.BUILD.bazel",
        patches = [":patches/visibility.patch"],
        mirrors = mirrors,
    )
