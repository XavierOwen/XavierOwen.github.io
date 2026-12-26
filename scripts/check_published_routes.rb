#!/usr/bin/env ruby
# frozen_string_literal: true

require "json"
require "yaml"
require "uri"
require "cgi"

ROOT = File.expand_path("..", __dir__)
SITE = File.expand_path(ENV.fetch("SITE_DIR", "_site"), ROOT)
ITEMS = JSON.parse(File.read(File.join(ROOT, "_data/content-index.json"), encoding: "UTF-8")).fetch("items")
NAV = YAML.safe_load_file(File.join(ROOT, "_data/navigation.yml")).fetch("main")
errors = []

# Check spelling against directory entries even on case-insensitive filesystems.
def exact_file?(root, relative)
  current = root
  relative.split("/").each do |part|
    return false unless File.directory?(current) && Dir.children(current).include?(part)
    current = File.join(current, part)
  end
  File.file?(current)
end

def output_candidates(url)
  path = URI::DEFAULT_PARSER.unescape(url.split(/[?#]/, 2).first.to_s).sub(%r{\A/+}, "")
  return ["index.html"] if path.empty?
  path.end_with?("/") ? ["#{path}index.html"] : ["#{path}.html", "#{path}/index.html", path]
end

routes = {}
ITEMS.each do |item|
  item.fetch("versions").each_value do |version|
    url = version.fetch("url")
    output = output_candidates(url).find { |candidate| exact_file?(SITE, candidate) }
    if !output
      errors << "Missing or case-mismatched work: #{item.fetch('content_id')} #{url}"
    elsif routes.key?(output.downcase)
      errors << "Duplicate output: #{routes[output.downcase]} and #{url} -> #{output}"
    else
      routes[output.downcase] = url
    end
  end
end

NAV.each do |entry|
  %w[zh en].each do |language|
    url = entry.fetch("url_#{language}")
    errors << "Missing or case-mismatched navigation: #{language} #{url}" unless output_candidates(url).any? { |candidate| exact_file?(SITE, candidate) }
  end
end

%w[index.html en/index.html].each do |file|
  next unless exact_file?(SITE, file)
  html = File.read(File.join(SITE, file), encoding: "UTF-8")
  nav = html[/<nav\b[^>]*\bid="site-nav"[^>]*>.*?<\/nav>/m]
  if !nav
    errors << "Missing primary navigation: #{file}"
    next
  end
  nav.scan(/\bhref="([^"]*)"/).flatten.each do |href|
    href = CGI.unescapeHTML(href)
    next unless href.start_with?("/") && !href.start_with?("//")
    errors << "Broken rendered navigation in #{file}: #{href}" unless output_candidates(href).any? { |candidate| exact_file?(SITE, candidate) }
  end
end

%w[archive-layout-with-content/index.html non-menu-page/index.html nmp/index.html nmp.html].each do |path|
  file = File.join(SITE, path)
  unless File.file?(file) && File.read(file).match?(%r{<link rel="canonical" href="[^"]*/sitemap/"})
    errors << "Expected former demo URL #{path} to redirect to the site index"
  end
end

%w[.env .env.example AGENTS.md CONTEXT.md build docs local musixtex.log prototype scripts docker-compose.yaml Gemfile.lock].each do |path|
  errors << "Local/development output published: #{path}" if File.exist?(File.join(SITE, path))
end

abort errors.join("\n") unless errors.empty?
puts "Published routes: #{ITEMS.size} works, #{routes.size} version outputs, #{NAV.size * 2} navigation links; no duplicate outputs or case mismatches."
