# Catan

## Building
Create a build directory
```bash
mkdir build
cmake -B build -DCMAKE_BUILD_TYPE=Release 
```
or replace `Release` with `Debug` for a debug build, then the targets listed in the table below
can be compiled with:
```bash
cmake --build build --target {TARGET}
```

| Target Name     | Description                                                        |
|-----------------|--------------------------------------------------------------------|
| `libcatan`      | library of *shared* functions between server and client            |
| `catan-server`  | server executable                                                  |
| `catan-client`  | client executable                                                  |
| `catan-test`    | unit test executable for both client and server                    |
| (`catan-bench`) | benchmark executable for both client and server (might be removed) |

## Documentation

### Doxygen

If Doxygen is installed, CMake generates a `doxygen` target. Build it with:

```bash
cmake --build build --target doxygen
```

The generated documentation will be available at:

```
build/docs/html/index.html
```

### Read the Docs

To build the Read the Docs documentation:

1. Install the required Python packages:

```bash
pip install -r docs/requirements.txt
```

2. Reconfigure CMake to ensure the target is available:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release .
```

3. Build the documentation:

```bash
cmake --build build --target readTheDocs
```

The documentation can then be accessed at:

```
build/docs/readTheDocs/index.html
```

