#!/bin/sh
# rivr - loopback HTTP/1.1, HTTPS (TLS 1.3), CGI/1.1, and FTP test driver for tests/tools/webling.rv
# Copyright (C) 2026 René Rebe <rene@exactco.de>
# SPDX-License-Identifier: GPL-2.0-only
d=$1
mkdir -p "$d/root/sub" "$d/root/cgi-bin" || exit 1
export LC_ALL=C

printf '<html><body>hello webling</body></html>\n' > "$d/root/index.html"
printf '0123456789abcdef\n' > "$d/root/data.txt"
printf 'from sub\n' > "$d/root/sub/hello.txt"
chmod 755 "$d/root" "$d/root/sub" "$d/root/cgi-bin"
chmod 644 "$d/root/index.html" "$d/root/data.txt" "$d/root/sub/hello.txt"
touch -d @1700000000 "$d/root/index.html" "$d/root/data.txt" "$d/root/sub/hello.txt"

cat <<'EOF' > "$d/root/cgi-bin/echo.sh"
#!/bin/sh
BODY=$(cat)
printf 'Status: 201 Created\r\n'
printf 'Content-Type: text/plain\r\n'
printf 'X-Cgi: yes\r\n'
printf '\r\n'
printf 'METHOD=%s QUERY=%s PATH_INFO=%s CL=%s CT=%s HTTPS=%s CUSTOM=%s BODY=%s\n' \
  "$REQUEST_METHOD" "$QUERY_STRING" "$PATH_INFO" "$CONTENT_LENGTH" "$CONTENT_TYPE" \
  "$HTTPS" "$HTTP_X_TEST" "$BODY"
EOF
chmod 755 "$d/root/cgi-bin/echo.sh"
touch -d @1700000000 "$d/root/cgi-bin/echo.sh"

cat <<'EOF' > "$d/test_client.c"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static int pick_port(void) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in a = {0};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;
    if (bind(fd, (struct sockaddr *)&a, sizeof(a)) < 0) { close(fd); return -1; }
    socklen_t al = sizeof(a);
    if (getsockname(fd, (struct sockaddr *)&a, &al) < 0) { close(fd); return -1; }
    int p = ntohs(a.sin_port);
    close(fd);
    return p;
}

static int tcp_conn(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in a = {0};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons((uint16_t)port);
    if (connect(fd, (struct sockaddr *)&a, sizeof(a)) < 0) { close(fd); return -1; }
    return fd;
}

static void send_all(int fd, const char *s, size_t n) {
    while (n > 0) {
        ssize_t r = write(fd, s, n);
        if (r <= 0) break;
        s += r;
        n -= (size_t)r;
    }
}

static void print_strip_cr(const char *s, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (s[i] != '\r') putchar((unsigned char)s[i]);
}

static void http_req(int port, const char *label, const char *req) {
    printf("== HTTP %s\n", label);
    int fd = tcp_conn(port);
    if (fd < 0) { printf("CONNECT FAIL\n"); return; }
    send_all(fd, req, strlen(req));
    char buf[4096];
    int last = '\n';
    ssize_t r;
    while ((r = read(fd, buf, sizeof(buf))) > 0) {
        print_strip_cr(buf, (size_t)r);
        last = (unsigned char)buf[r - 1];
    }
    if (last != '\n') putchar('\n');
    close(fd);
}

static void http_keepalive(int port) {
    printf("== HTTP keep-alive\n");
    int fd = tcp_conn(port);
    if (fd < 0) { printf("CONNECT FAIL\n"); return; }
    const char *r1 = "GET /data.txt HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n";
    const char *r2 = "GET /sub/hello.txt HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    send_all(fd, r1, strlen(r1));
    char buf[4096];
    size_t got = 0;
    while (got < sizeof(buf) - 1) {
        ssize_t r = read(fd, buf + got, sizeof(buf) - 1 - got);
        if (r <= 0) break;
        got += (size_t)r;
        buf[got] = 0;
        if (strstr(buf, "0123456789abcdef\n")) break;
    }
    print_strip_cr(buf, got);
    send_all(fd, r2, strlen(r2));
    ssize_t r;
    while ((r = read(fd, buf, sizeof(buf))) > 0)
        print_strip_cr(buf, (size_t)r);
    close(fd);
}

static void http_stream_big(int port, size_t expected_len) {
    printf("== HTTP GET /big.bin\n");
    int fd = tcp_conn(port);
    if (fd < 0) { printf("CONNECT FAIL\n"); return; }
    const char *req = "GET /big.bin HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    send_all(fd, req, strlen(req));
    char buf[8192];
    size_t total = 0, body = 0;
    int in_body = 0;
    unsigned int csum = 0;
    char hdr[1024];
    size_t hlen = 0;
    ssize_t r;
    while ((r = read(fd, buf, sizeof(buf))) > 0) {
        total += (size_t)r;
        if (!in_body) {
            size_t copy = (size_t)r;
            if (hlen + copy >= sizeof(hdr)) copy = sizeof(hdr) - 1 - hlen;
            memcpy(hdr + hlen, buf, copy);
            hlen += copy;
            hdr[hlen] = 0;
            char *sep = strstr(hdr, "\r\n\r\n");
            if (sep) {
                size_t hbytes = (size_t)(sep - hdr) + 4;
                size_t prev = total - (size_t)r;
                size_t boff = hbytes - prev;
                in_body = 1;
                for (size_t i = boff; i < (size_t)r; i++) {
                    csum = (csum * 31u) + (unsigned char)buf[i];
                    body++;
                }
            }
        } else {
            for (size_t i = 0; i < (size_t)r; i++) {
                csum = (csum * 31u) + (unsigned char)buf[i];
                body++;
            }
        }
    }
    close(fd);
    printf("big.bin body=%zu match=%d csum=%u\n", body, body == expected_len, csum);
}

static int ftp_readline(FILE *fp, char *buf, size_t cap) {
    if (!fgets(buf, (int)cap, fp)) return 0;
    size_t n = strlen(buf);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) buf[--n] = 0;
    return 1;
}

static void ftp_read_resp(FILE *fp, char *last, size_t cap, int norm_pasv) {
    char line[512];
    int multi = 0;
    char code[4] = {0};
    while (ftp_readline(fp, line, sizeof(line))) {
        if (norm_pasv && strncmp(line, "227 ", 4) == 0) {
            printf("227 Entering Passive Mode (127,0,0,1,P1,P2).\n");
        } else if (norm_pasv && strncmp(line, "229 ", 4) == 0) {
            printf("229 Entering Extended Passive Mode (|||PORT|).\n");
        } else {
            printf("%s\n", line);
        }
        strncpy(last, line, cap - 1);
        last[cap - 1] = 0;
        if (!multi) {
            if (strlen(line) >= 4 && line[3] == '-') {
                memcpy(code, line, 3);
                multi = 1;
            } else {
                break;
            }
        } else {
            if (strncmp(line, code, 3) == 0 && line[3] == ' ') break;
        }
    }
}

static int parse_pasv_port(const char *line) {
    const char *p = strchr(line, '(');
    if (!p) return -1;
    int h1, h2, h3, h4, p1, p2;
    if (sscanf(p + 1, "%d,%d,%d,%d,%d,%d", &h1, &h2, &h3, &h4, &p1, &p2) != 6) return -1;
    return p1 * 256 + p2;
}

static int parse_epsv_port(const char *line) {
    const char *p = strstr(line, "|||");
    if (!p) return -1;
    return atoi(p + 3);
}

static void read_data_port(int dport) {
    int dfd = tcp_conn(dport);
    if (dfd < 0) { printf("DATA CONNECT FAIL\n"); return; }
    char buf[4096];
    ssize_t r;
    while ((r = read(dfd, buf, sizeof(buf))) > 0)
        print_strip_cr(buf, (size_t)r);
    close(dfd);
}

static void ftp_test(int port) {
    printf("== FTP session\n");
    int fd = tcp_conn(port);
    if (fd < 0) { printf("FTP CONNECT FAIL\n"); return; }
    FILE *fp = fdopen(fd, "r+");
    if (!fp) { close(fd); return; }
    char last[512];

    ftp_read_resp(fp, last, sizeof(last), 0);

    const char *cmds[] = {
        "USER anonymous", "PASS test@", "SYST", "FEAT", "NOOP",
        "PWD", "CWD sub", "PWD", "CDUP", "PWD", "TYPE I", "SIZE data.txt"
    };
    for (size_t i = 0; i < sizeof(cmds) / sizeof(cmds[0]); i++) {
        fprintf(fp, "%s\r\n", cmds[i]);
        fflush(fp);
        ftp_read_resp(fp, last, sizeof(last), 0);
    }

    fprintf(fp, "PASV\r\n"); fflush(fp);
    ftp_read_resp(fp, last, sizeof(last), 1);
    int p1 = parse_pasv_port(last);
    fprintf(fp, "LIST\r\n"); fflush(fp);
    ftp_read_resp(fp, last, sizeof(last), 0);
    printf("-- LIST data:\n");
    read_data_port(p1);
    ftp_read_resp(fp, last, sizeof(last), 0);

    fprintf(fp, "PASV\r\n"); fflush(fp);
    ftp_read_resp(fp, last, sizeof(last), 1);
    int p2 = parse_pasv_port(last);
    int dfd = tcp_conn(p2);
    fprintf(fp, "RETR data.txt\r\n"); fflush(fp);
    ftp_read_resp(fp, last, sizeof(last), 0);
    printf("-- RETR data.txt:\n");
    char buf[4096];
    ssize_t r;
    while ((r = read(dfd, buf, sizeof(buf))) > 0)
        print_strip_cr(buf, (size_t)r);
    close(dfd);
    ftp_read_resp(fp, last, sizeof(last), 0);

    fprintf(fp, "EPSV\r\n"); fflush(fp);
    ftp_read_resp(fp, last, sizeof(last), 1);
    int p3 = parse_epsv_port(last);
    fprintf(fp, "RETR sub/hello.txt\r\n"); fflush(fp);
    ftp_read_resp(fp, last, sizeof(last), 0);
    printf("-- RETR sub/hello.txt:\n");
    read_data_port(p3);
    ftp_read_resp(fp, last, sizeof(last), 0);

    const char *tail[] = { "CWD /../../etc", "CWD /../..", "PWD", "FOOBAR", "QUIT" };
    for (size_t i = 0; i < sizeof(tail) / sizeof(tail[0]); i++) {
        fprintf(fp, "%s\r\n", tail[i]);
        fflush(fp);
        ftp_read_resp(fp, last, sizeof(last), 0);
    }

    fclose(fp);
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "ports") == 0) {
        int p1 = pick_port(), p2 = pick_port(), p3 = pick_port();
        if (p1 < 0 || p2 < 0 || p3 < 0) return 1;
        printf("%d %d %d\n", p1, p2, p3);
        return 0;
    }
    if (argc == 3 && strcmp(argv[1], "wait") == 0) {
        int port = atoi(argv[2]);
        for (int i = 0; i < 100; i++) {
            int fd = tcp_conn(port);
            if (fd >= 0) { close(fd); return 0; }
            usleep(20000);
        }
        return 1;
    }
    if (argc == 4 && strcmp(argv[1], "run") == 0) {
        int hp = atoi(argv[2]), fp = atoi(argv[3]);
        http_req(hp, "GET /index.html", "GET /index.html HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        http_req(hp, "GET /", "GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        http_req(hp, "GET /sub", "GET /sub HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        http_req(hp, "GET /sub/", "GET /sub/ HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        http_req(hp, "HEAD /data.txt", "HEAD /data.txt HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        http_req(hp, "Range 2-5", "GET /data.txt HTTP/1.1\r\nHost: localhost\r\nRange: bytes=2-5\r\nConnection: close\r\n\r\n");
        http_req(hp, "Range -5", "GET /data.txt HTTP/1.1\r\nHost: localhost\r\nRange: bytes=-5\r\nConnection: close\r\n\r\n");
        http_req(hp, "Range 416", "GET /data.txt HTTP/1.1\r\nHost: localhost\r\nRange: bytes=99-\r\nConnection: close\r\n\r\n");
        http_req(hp, "If-None-Match 304", "GET /data.txt HTTP/1.1\r\nHost: localhost\r\nIf-None-Match: W/\"6553f100-11\"\r\nConnection: close\r\n\r\n");
        http_req(hp, "If-None-Match miss", "GET /data.txt HTTP/1.1\r\nHost: localhost\r\nIf-None-Match: \"deadbeef-1\"\r\nConnection: close\r\n\r\n");
        http_req(hp, "If-Modified-Since 304", "GET /data.txt HTTP/1.1\r\nHost: localhost\r\nIf-Modified-Since: Tue, 14 Nov 2023 22:13:20 GMT\r\nConnection: close\r\n\r\n");
        http_req(hp, "If-Modified-Since miss", "GET /data.txt HTTP/1.1\r\nHost: localhost\r\nIf-Modified-Since: Mon, 13 Nov 2023 00:00:00 GMT\r\nConnection: close\r\n\r\n");
        http_req(hp, "If-Range match", "GET /data.txt HTTP/1.1\r\nHost: localhost\r\nRange: bytes=0-3\r\nIf-Range: \"6553f100-11\"\r\nConnection: close\r\n\r\n");
        http_req(hp, "If-Range stale", "GET /data.txt HTTP/1.1\r\nHost: localhost\r\nRange: bytes=0-3\r\nIf-Range: \"stale\"\r\nConnection: close\r\n\r\n");
        http_req(hp, "GET /missing", "GET /missing HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        http_req(hp, "GET /../etc/passwd", "GET /../etc/passwd HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        http_req(hp, "GET /%64%61%74%61.txt", "GET /%64%61%74%61.txt HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        http_req(hp, "POST /index.html", "POST /index.html HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        http_req(hp, "CGI GET", "GET /cgi-bin/echo.sh/extra?a=1&b=2 HTTP/1.1\r\nHost: localhost\r\nX-Test: hi\r\nConnection: close\r\n\r\n");
        http_req(hp, "CGI POST CL", "POST /cgi-bin/echo.sh HTTP/1.1\r\nHost: localhost\r\nContent-Type: text/plain\r\nContent-Length: 11\r\nConnection: close\r\n\r\nhello world");
        http_req(hp, "CGI POST chunked", "POST /cgi-bin/echo.sh HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n5\r\nchunk\r\n6\r\n-data!\r\n0\r\n\r\n");
        http_req(hp, "Bad Request", "GARBAGE\r\n\r\n");
        http_keepalive(hp);
        http_stream_big(hp, 140000);
        ftp_test(fp);
        return 0;
    }
    return 1;
}
EOF

cc -O2 "$d/test_client.c" -o "$d/test_client" || exit 1

# generate a 140000-byte deterministic file (> 2 * 64 KiB chunks)
awk 'BEGIN { for (i = 0; i < 14000; i++) printf "0123456789" }' > "$d/root/big.bin"
chmod 644 "$d/root/big.bin"
touch -d @1700000000 "$d/root/big.bin"

set -- $("$d/test_client" ports)
HTTP_PORT=$1
TLS_PORT=$2
FTP_PORT=$3
[ -n "$HTTP_PORT" ] && [ -n "$TLS_PORT" ] && [ -n "$FTP_PORT" ] || exit 1

$PROG -i 127.0.0.1 -p "$HTTP_PORT" -s "$TLS_PORT" -f "$FTP_PORT" -c "$d/root" -g /cgi-bin > "$d/srv.out" 2> "$d/srv.err" &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null; rm -rf "$d"' EXIT

"$d/test_client" wait "$HTTP_PORT" || exit 1
"$d/test_client" run "$HTTP_PORT" "$FTP_PORT" | sed 's/^\(d[^ ]* 1 ftp ftp \)[0-9][0-9]*/\1DIR/'

python3 - "$TLS_PORT" <<'PY'
import socket, ssl, sys
port = int(sys.argv[1])

def tls_req(req):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    raw = socket.create_connection(("127.0.0.1", port), timeout=5)
    s = ctx.wrap_socket(raw, server_hostname="localhost")
    s.sendall(req)
    out = bytearray()
    while True:
        chunk = s.recv(8192)
        if not chunk:
            break
        out.extend(chunk)
    s.close()
    return bytes(out).replace(b"\r", b"")

print("== HTTPS GET /data.txt")
sys.stdout.write(tls_req(b"GET /data.txt HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").decode())

print("== HTTPS CGI POST")
sys.stdout.write(tls_req(b"POST /cgi-bin/echo.sh HTTP/1.1\r\nHost: localhost\r\nContent-Type: text/plain\r\nContent-Length: 7\r\nConnection: close\r\n\r\ntlsbody").decode())

print("== HTTPS GET /big.bin")
r = tls_req(b"GET /big.bin HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
body = r.split(b"\n\n", 1)[1]
csum = 0
for b in body:
    csum = ((csum * 31) + b) & 0xffffffff
print(f"https big.bin body={len(body)} match={int(len(body)==140000)} csum={csum}")
PY

printf '== help\n'
$PROG --help
