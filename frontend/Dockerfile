# The dashboard: built with Node, served by unprivileged nginx, which also proxies /api and /aas so the browser
# talks to a single origin.

FROM node:22.23.4-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
RUN npm run build

FROM nginxinc/nginx-unprivileged:1.30.6-alpine
ENV PREDMAINT_API_UPSTREAM=platform:8010 PREDMAINT_AAS_UPSTREAM=aas:8081
COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 8080
