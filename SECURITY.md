# Security policy

## Supported versions

Imagent is in beta. Only the latest release on PyPI gets security fixes.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use GitHub's private reporting instead: go to the
[Security tab](https://github.com/the-walkerrr/Imagent/security/advisories/new) of the repository and choose **Report a vulnerability**.

Say what you found, how to reproduce it, and which version and operating system you used. You can expect a first reply within a week.

## What counts

Imagent runs on your computer and sends nothing off it, except the downloads `imagent setup` makes (Ollama's official build, the models from Ollama's registry, and the test pictures from this project's GitHub release). Every download is checked against a checksum. Reports about those checks, about how files are unpacked, about the local database and about how folders and file names are handled are all in scope.
