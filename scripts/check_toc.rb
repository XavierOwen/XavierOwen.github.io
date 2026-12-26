#!/usr/bin/env ruby
# frozen_string_literal: true

require "cgi"
require "pathname"

site = Pathname.new(__dir__).parent.join("_site")
failures = []
count = 0
Dir.glob(site.join("**/*.html")).sort.each do |path|
  html = File.read(path)
  nav = html[/<nav class="article-toc".*?<\/nav>/m]
  next unless nav
  count += 1
  ids = html.scan(/\bid="([^"]+)"/).flatten
  nav.scan(/href="#([^"]+)"/).flatten.each do |fragment|
    id = CGI.unescapeHTML(fragment)
    failures << "#{path}: missing or ambiguous TOC target #{id}" unless ids.count(id) == 1
  end
end
failures << "No article table of contents found" if count.zero?
unless failures.empty?
  warn failures.join("\n")
  exit 1
end
puts "Article TOC targets verified for #{count} pages."
