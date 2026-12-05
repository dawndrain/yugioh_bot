// Compile a .lua file to bytecode with the exact Lua build ocgcore uses.
// Usage: luadump input.lua output.luac
#include <cstdio>
#include <lauxlib.h>
#include <lua.h>

static int writer(lua_State*, const void* p, size_t sz, void* ud) {
    return fwrite(p, 1, sz, static_cast<FILE*>(ud)) != sz;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: luadump in.lua out.luac\n");
        return 2;
    }
    lua_State* L = luaL_newstate();
    if (luaL_loadfile(L, argv[1]) != LUA_OK) {
        fprintf(stderr, "%s\n", lua_tostring(L, -1));
        return 1;
    }
    FILE* f = fopen(argv[2], "wb");
    if (!f || lua_dump(L, writer, f, 0) != 0) {
        fprintf(stderr, "dump failed\n");
        return 1;
    }
    fclose(f);
    return 0;
}
