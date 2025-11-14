FROM golang:1.22-alpine AS build

WORKDIR /app
RUN apk add --no-cache git

COPY go.mod ./
RUN go mod download

COPY . .

# ดึง dependency ให้ครบ
RUN go mod tidy

# ติดตั้ง swag CLI
RUN go install github.com/swaggo/swag/cmd/swag@latest

# generate swagger docs (จะสร้างโฟลเดอร์ docs/)
RUN $(go env GOPATH)/bin/swag init -g main.go

# build binary
RUN go build -o server main.go

# ----- runtime image -----
FROM alpine:3.20

WORKDIR /app

COPY --from=build /app/server .

# ค่า default ของ DSN (ใช้กับ docker-compose)
ENV DB_DSN=postgres://fluser:flpass@db:5432/flobserver?sslmode=disable

EXPOSE 8080

CMD ["./server"]
