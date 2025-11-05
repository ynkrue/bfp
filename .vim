let flags = "-Wall" . " -Wextra" . " -g" . " -march=core-avx2"

let debugFlags = flags . " -ggdb -O0"
let releaseFlags = flags . " -O3 -march=native"

nnoremap <leader><leader>c :execute "T cmake -B cmake-build-debug -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS=" . shellescape(debugFlags) . " -DCMAKE_EXPORT_COMPILE_COMMANDS=1  && /usr/bin/rm -f compile_commands.json && ln -s cmake-build-debug/compile_commands.json ./compile_commands.json"<CR>
nnoremap <leader><leader>b :T cmake --build cmake-build-debug --target bfp bfp-test -j 8<CR>
nnoremap <leader><leader>t :T cmake --build cmake-build-debug --target bfp-test -j 8 && cmake-build-debug/test/bfp-test<CR>
nnoremap <leader><leader>d :T cmake --build cmake-build-debug --target readTheDocs<CR>

nnoremap <leader><leader>C :execute "T cmake -B cmake-build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=" . shellescape(releaseFlags) . " -DCMAKE_EXPORT_COMPILE_COMMANDS=1  && /usr/bin/rm -f compile_commands.json && ln -s cmake-build-release/compile_commands.json ./compile_commands.json"<CR>
nnoremap <leader><leader>B :T cmake --build cmake-build-release --target bfp bfp-test -j 8<CR>
nnoremap <leader><leader>T :T cmake --build cmake-build-release --target bfp-test -j 8 && cmake-build-release/test/bfp-test<CR>

command Bench :T cmake --build cmake-build-release --target bfp-bench -j 12 && ./cmake-build-release/test/bfp-bench<CR>
command TestAll :T scripts/testAllVariants.sh ~/bfp-builds

lua<<EOF
local dap = require('dap')
dap.adapters.gdb = {
  id = 'gdb',
  type = 'executable',
  command = 'gdb',
  args = {'--quiet', '--interpreter=dap'}
}

dap.configurations.cpp = {
  {
    name = 'Launch',
    type = 'gdb',
    request = 'launch',
    program = 'cmake-build-debug/test/bfp-test',
    cwd = '${workspaceFolder}',
    stopOnEntry = false,
    args = {},
    runInTerminal = true,
  },
}
EOF

