#!/usr/bin/env ruby
# frozen_string_literal: true

require "yaml"
require "cgi"
require "date"
require "uri"

root = File.expand_path("..", __dir__)
site = ENV.fetch("SITE_DIR", File.join(root, "_site"))
failures = []
documents = Dir.glob(File.join(root, "{_notes,_spirits,_projects,_publications,_posts,_teaching}/**/*.{md,html}")).filter_map do |path|
  content = File.read(path)
  front = content.match(/\A---\s*\n(.*?)\n---/m)
  next unless front
  data = YAML.safe_load(front[1], permitted_classes: [Date, Time], aliases: true) || {}
  next if data["published"] == false
  [path, data]
end

tags = documents.flat_map { |_, data| Array(data["tags"]) }.uniq
index = File.read(File.join(site, "tags", "index.html"))
links = index.scan(%r{href="/tags/([^"/]+)/"}).flatten.map { |s| URI::DEFAULT_PARSER.unescape(CGI.unescapeHTML(s)) }.uniq
failures << "Tag index differs from published tags: #{(tags - links) + (links - tags)}" unless links.sort == tags.sort
directories = Dir.children(File.join(site, "tags"))
tags.each do |tag|
  target = File.join(site, "tags", tag, "index.html")
  failures << "Missing tag page: #{tag}" unless directories.include?(tag) && File.file?(target)
  next if tag == tag.downcase || !File.file?(target)
  legacy = File.join(site, "tags", tag.downcase, "index.html")
  unless File.file?(legacy) && (File.identical?(target, legacy) || URI::DEFAULT_PARSER.unescape(File.read(legacy)).include?(%{href="/tags/#{tag}/"}))
    failures << "Missing legacy lowercase alias for #{tag}"
  end
end
newsletter = File.read(File.join(site, "tags", "公众号文章", "index.html"))
count = documents.count { |_, data| Array(data["tags"]).include?("公众号文章") }
failures << "Incomplete WeChat topic" unless newsletter.scan(/class="archive__item-title"/).size == count

%w[notes spirits projects].each do |collection|
  archive = File.join(site, collection, "index.html")
  unless File.file?(archive)
    failures << "Missing #{collection} archive"
    next
  end
  ids = File.read(archive).scan(/class="archive__item" data-content-id="([^"]+)"/).flatten
  expected = documents.filter_map { |path, data| data["content_id"] if path.start_with?(File.join(root, "_#{collection}/")) }
  failures << "#{collection} archive ID mismatch: missing #{expected - ids}, unexpected #{ids - expected} or duplicate entries" unless ids.sort == expected.sort
end

abort failures.join("\n") unless failures.empty?
puts "Taxonomy checks passed for #{tags.size} tags and all collection archives."
