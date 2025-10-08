# DPHPC Project Block Floating Point

## Documentation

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

